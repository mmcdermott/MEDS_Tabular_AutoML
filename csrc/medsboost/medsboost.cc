// medsboost: histogram gradient boosting (binary log-loss) for wide, sparse, mostly-zero tabular
// data.
//
// Same algorithm as LightGBM in MEDS-Tab's configuration: Newton boosting from the log-odds of the
// base rate, per-feature value histograms (<= max_bin bins, zero has its own bin), leaf-wise growth
// to num_leaves leaves, min_child_samples / min_sum_hessian / lambda_l2 split constraints,
// learning-rate shrinkage, per-tree bagging, early stopping on tuning log-loss. Columns can be
// grouped into slots (one code and aggregation, all windows); each tree then uses one column per
// slot (from precomputed layouts, or a sample redrawn every `refresh` trees).
//
// Engineering for ~1e5 columns and ~1e3 non-zeros per row:
//  * absent entries (zero bin) are never stored or scanned: a node's zero-bin statistics = node
//  totals - other bins;
//  * active features: a feature with fewer than min_child_samples non-zero rows in a node cannot
//  split it or any
//    descendant, so all its per-bin work is skipped there (exact);
//  * a row-major subset of the sampled columns, cut into feature chunks (16-bit bin ids local to
//    each chunk) with per-row chunk offsets, so each split is one parallel pass over chunks:
//    smaller child's histogram, larger child by subtraction from the parent, best split of both
//    children;
//  * root histograms by streaming rows; partitions through a per-row bin array of the split
//    feature, kept for later splits on it; software prefetching.
//
// C ABI (ctypes, MEDS_tabular_automl/medsboost): medsboost_train / medsboost_predict /
// medsboost_save / medsboost_save_ex / medsboost_load / medsboost_feature_importance /
// medsboost_free; streaming input: medsboost_binner_*, medsboost_train_binned and
// medsboost_train_rows.
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// Software prefetch (a hint; no effect on results).
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#define MEDSBOOST_PREFETCH(p) _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0)
#elif defined(_MSC_VER)
#define MEDSBOOST_PREFETCH(p) ((void)(p))
#else
#define MEDSBOOST_PREFETCH(p) __builtin_prefetch(p)
#endif

namespace {

using Clock = std::chrono::steady_clock;
double secs(Clock::time_point a) { return std::chrono::duration<double>(Clock::now() - a).count(); }

struct Feat {
  int nbin = 0;           // number of bins (<= max_bin)
  int zero_bin = 0;       // bin holding 0 and absent entries
  std::vector<float> ub;  // ub[k]: upper bound of bin k (ascending; last = +inf)
};

// A column that is never split on (no non-zero values, or dropped): one bin, holding everything.
void set_unusable(Feat* f) {
  f->nbin = 1;
  f->zero_bin = 0;
  f->ub = {std::numeric_limits<float>::infinity()};
}

int to_bin(const Feat& f, float v) {
  return static_cast<int>(std::lower_bound(f.ub.begin(), f.ub.end(), v) - f.ub.begin());
}

// Bins for one column from its sorted non-zero values. Zero (absent) gets its own bin; negative and
// positive values are cut into equal-count bins (each distinct value its own bin when they fit),
// bins share max_bin - 1 slots in proportion to their counts.
void make_bins(std::vector<float>& vals, int max_bin, Feat* out) {
  std::sort(vals.begin(), vals.end());
  std::vector<float> dv;
  std::vector<int64_t> dc;
  for (float v : vals) {
    if (!dv.empty() && v == dv.back()) {
      ++dc.back();
    } else {
      dv.push_back(v);
      dc.push_back(1);
    }
  }
  const auto split =
      std::lower_bound(dv.begin(), dv.end(), 0.0f) - dv.begin();  // dv[0:split) < 0 < dv[split:)
  struct Range {
    float lo, hi;
  };
  std::vector<Range> neg_bins, pos_bins;
  auto cut = [&](int64_t a, int64_t b, int k,
                 std::vector<Range>* bins) {  // distinct values [a, b) into <= k bins
    if (b <= a || k <= 0) return;
    if (b - a <= k) {
      for (int64_t i = a; i < b; ++i) bins->push_back({dv[i], dv[i]});
      return;
    }
    int64_t total = 0;
    for (int64_t i = a; i < b; ++i) total += dc[i];
    double target = static_cast<double>(total) / k;
    int64_t acc = 0;
    int64_t start = a;
    int made = 0;
    for (int64_t i = a; i < b; ++i) {
      acc += dc[i];
      const int64_t left_distinct = b - i - 1;
      const int left_bins = k - made - 1;
      if ((acc >= target && left_bins > 0 && left_distinct >= left_bins) || i == b - 1) {
        bins->push_back({dv[start], dv[i]});
        ++made;
        start = i + 1;
        if (left_bins > 0) {
          int64_t rest = 0;
          for (int64_t j = i + 1; j < b; ++j) rest += dc[j];
          target = static_cast<double>(rest) / left_bins;
        }
        acc = 0;
      }
    }
  };
  int64_t cnt_neg = 0, cnt_pos = 0;
  for (int64_t i = 0; i < split; ++i) cnt_neg += dc[i];
  for (int64_t i = split; i < static_cast<int64_t>(dv.size()); ++i) cnt_pos += dc[i];
  const int avail = max_bin - 1;
  const int64_t n_neg = split, n_pos = static_cast<int64_t>(dv.size()) - split;
  int k_neg = 0, k_pos = 0;
  if (n_neg + n_pos <= avail) {
    k_neg = static_cast<int>(n_neg);
    k_pos = static_cast<int>(n_pos);
  } else {
    k_neg = n_neg == 0 ? 0
                       : std::max(1, static_cast<int>(std::lround(avail * double(cnt_neg) /
                                                                  (cnt_neg + cnt_pos))));
    // Positive values keep at least one bin, as negative values do; otherwise they would share the
    // zero bin (when >= ~96% of the non-zeros are negative) and look absent.
    if (n_pos > 0) k_neg = std::min(k_neg, avail - 1);
    k_neg = static_cast<int>(std::min<int64_t>(k_neg, n_neg));
    k_pos = static_cast<int>(std::min<int64_t>(avail - k_neg, n_pos));
    k_neg = static_cast<int>(std::min<int64_t>(avail - k_pos, n_neg));
  }
  cut(0, split, k_neg, &neg_bins);
  cut(split, static_cast<int64_t>(dv.size()), k_pos, &pos_bins);
  std::vector<Range> bins = neg_bins;
  out->zero_bin = static_cast<int>(bins.size());
  bins.push_back({0.0f, 0.0f});
  bins.insert(bins.end(), pos_bins.begin(), pos_bins.end());
  out->nbin = static_cast<int>(bins.size());
  out->ub.resize(bins.size());
  for (size_t k = 0; k + 1 < bins.size(); ++k) out->ub[k] = 0.5f * (bins[k].hi + bins[k + 1].lo);
  out->ub.back() = std::numeric_limits<float>::infinity();
}

// Histogram bins and the interleaved (g, h) the histogram passes read, in single (HB32) or double
// (HB64) precision, chosen per training call (params[17]); the trainer is compiled for both.
// Single: half the memory traffic, ~19% faster training with the same held-out AUROC on 10 MIMIC-IV
// tasks of up to ~500k rows. A float bin sum stops absorbing small hessians once it is large, so
// with millions of rows in a bin its totals drift and splits are chosen on wrong gains: double
// avoids that. Sums that need it (node totals, leaf values, scores) stay double either way.
struct HB32 {  // histogram bin, single precision: 12 bytes
  float g, h;
  int32_t c;
};
struct HB64 {  // histogram bin, double precision: 24 bytes
  double g, h;
  int64_t c;
};

// Allocator that leaves new elements uninitialized on resize: histogram buffers are recycled across
// splits and layouts, and every bin is written before it is read.
template <class T>
struct NoInit : std::allocator<T> {
  template <class U>
  struct rebind {
    using other = NoInit<U>;
  };
  NoInit() = default;
  template <class U>
  NoInit(const NoInit<U>&) noexcept {}
  template <class U>
  void construct(U* p) noexcept {
    ::new (static_cast<void*>(p)) U;
  }
  template <class U, class... A>
  void construct(U* p, A&&... a) {
    ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
  }
};
template <class HB>
using HBVec = std::vector<HB, NoInit<HB>>;

struct Split {
  double gain = -1.0;  // > 0 when valid
  int feat = -1;       // local feature id (in the tree's sampled set)
  int thr = 0;         // left = bin <= thr
  double gl = 0, hl = 0;
  int64_t cl = 0;
};

struct Node {  // tree node; leaves are encoded as ~leaf_index in children
  int feat;    // global feature id
  int thr;
  int left, right;
  // Statistics of the tree's (bagged) training rows, as LightGBM reports them:
  double gain = 0;    // split gain: G_L^2/(H_L+lambda) + G_R^2/(H_R+lambda) - G^2/(H+lambda)
  double hess = 0;    // cover: hessian sum of the rows reaching the node
  int64_t count = 0;  // rows reaching the node
};

struct Tree {
  std::vector<Node> nodes;
  std::vector<double> leaf_value;
  std::vector<double> leaf_hess;    // per leaf, as Node::hess
  std::vector<int64_t> leaf_count;  // per leaf, as Node::count
};

// Evaluation set (tuning / held-out) as column-major non-zero-bin entries (rows ascending within
// each column), plus per-row bin arrays (255 = zero bin) of the features the trees split on, filled
// on first use up to a memory cap.
struct ColBins {
  int64_t n = 0;
  std::vector<int64_t> ptr;  // per column
  std::vector<int32_t> row;
  std::vector<uint8_t> bin;
  std::vector<int32_t> dense_of;
  std::vector<std::vector<uint8_t>> dense;
  int64_t max_dense = 0;
  // Per-row bins of feature f, or nullptr past the memory cap (then use bin_of).
  const uint8_t* dense_bins(int f) {
    if (dense_of[f] < 0) {
      if (static_cast<int64_t>(dense.size()) >= max_dense) return nullptr;
      dense_of[f] = static_cast<int32_t>(dense.size());
      dense.emplace_back(n, uint8_t{255});
      uint8_t* d = dense.back().data();
      for (int64_t j = ptr[f]; j < ptr[f + 1]; ++j) d[row[j]] = bin[j];
    }
    return dense[dense_of[f]].data();
  }
  int bin_of(int64_t r, int f, int zero_bin) const {
    const int32_t* a = row.data() + ptr[f];
    const int32_t* b = row.data() + ptr[f + 1];
    const int32_t* p = std::lower_bound(a, b, static_cast<int32_t>(r));
    return (p != b && *p == r) ? bin[p - row.data()] : zero_bin;
  }
};

// CSR input (float values) -> ColBins keeping only non-zero-bin entries.
ColBins bin_csr_cols(int64_t n, int64_t m_cols, const int64_t* ptr, const int32_t* idx,
                     const float* val, const std::vector<Feat>& feats, int threads) {
  ColBins cb;
  cb.n = n;
  const int T = std::max(1, threads);
  std::vector<int64_t> cnt(static_cast<size_t>(T) * (m_cols + 1), 0);  // per (thread, column)
#pragma omp parallel for schedule(static, 1)
  for (int t = 0; t < T; ++t) {
    int64_t* ct = cnt.data() + static_cast<size_t>(t) * (m_cols + 1);
    for (int64_t r = n * t / T; r < n * (t + 1) / T; ++r)
      for (int64_t j = ptr[r]; j < ptr[r + 1]; ++j) {
        const Feat& f = feats[idx[j]];
        if (f.nbin >= 2 && to_bin(f, val[j]) != f.zero_bin) ++ct[idx[j]];
      }
  }
  cb.ptr.assign(m_cols + 1, 0);
  int64_t acc = 0;
  for (int64_t c = 0; c < m_cols; ++c) {
    cb.ptr[c] = acc;
    for (int t = 0; t < T; ++t) {
      const int64_t v = cnt[static_cast<size_t>(t) * (m_cols + 1) + c];
      cnt[static_cast<size_t>(t) * (m_cols + 1) + c] = acc;
      acc += v;
    }
  }
  cb.ptr[m_cols] = acc;
  cb.row.resize(acc);
  cb.bin.resize(acc);
#pragma omp parallel for schedule(static, 1)
  for (int t = 0; t < T; ++t) {
    int64_t* ct = cnt.data() + static_cast<size_t>(t) * (m_cols + 1);
    for (int64_t r = n * t / T; r < n * (t + 1) / T; ++r)
      for (int64_t j = ptr[r]; j < ptr[r + 1]; ++j) {
        const Feat& f = feats[idx[j]];
        if (f.nbin < 2) continue;
        const int b = to_bin(f, val[j]);
        if (b != f.zero_bin) {
          const int64_t o = ct[idx[j]]++;
          cb.row[o] = static_cast<int32_t>(r);
          cb.bin[o] = static_cast<uint8_t>(b);
        }
      }
  }
  cb.dense_of.assign(m_cols, -1);
  cb.max_dense = (int64_t{256} << 20) / std::max<int64_t>(n, 1);
  return cb;
}

// Leaf index of row r of an evaluation set; d[node] = per-row bins of the node's feature, or
// nullptr.
int route_cols(const Tree& t, const ColBins& cb, const std::vector<const uint8_t*>& d, int64_t r,
               const std::vector<Feat>& feats) {
  int node = 0;
  while (node >= 0) {
    const Node& tn = t.nodes[node];
    const int zb = feats[tn.feat].zero_bin;
    int bin;
    if (d[node] != nullptr) {
      const uint8_t v = d[node][r];
      bin = v == 255 ? zb : v;
    } else {
      bin = cb.bin_of(r, tn.feat, zb);
    }
    node = bin <= tn.thr ? tn.left : tn.right;
  }
  return ~node;
}

double logloss(const std::vector<double>& s, const float* y) {
  double t = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    const double p = 1.0 / (1.0 + std::exp(-s[i]));
    t -= y[i] > 0.5f ? std::log(std::max(p, 1e-15)) : std::log(std::max(1 - p, 1e-15));
  }
  return t / s.size();
}

// A trained model: init score, trees (up to the best iteration), and the bins of the features the
// trees use.
struct Model {
  int64_t m_cols = 0;
  double init = 0;
  bool has_stats = true;  // false for a model loaded from a file saved without node statistics
  std::vector<Tree> trees;
  std::vector<int> fpos;  // global feature -> index in fs (-1 if unused)
  std::vector<Feat> fs;   // bins of used features
  std::vector<int> fids;  // global feature ids of fs
  void index() {
    fpos.assign(m_cols, -1);
    for (size_t i = 0; i < fids.size(); ++i) fpos[fids[i]] = static_cast<int>(i);
  }
};

// Raw score of one CSR row (indices sorted ascending).
double predict_row(const Model& m, const int32_t* idx, const float* val, int64_t len) {
  double s = m.init;
  for (const Tree& t : m.trees) {
    if (t.leaf_value.size() == 1) {
      s += t.leaf_value[0];
      continue;
    }
    int node = 0;
    while (node >= 0) {
      const Node& tn = t.nodes[node];
      const Feat& f = m.fs[m.fpos[tn.feat]];
      const int32_t* p = std::lower_bound(idx, idx + len, tn.feat);
      const int bin = (p != idx + len && *p == tn.feat) ? to_bin(f, val[p - idx]) : f.zero_bin;
      node = bin <= tn.thr ? tn.left : tn.right;
    }
    s += t.leaf_value[~node];
  }
  return s;
}

// Path-dependent TreeSHAP (Lundberg, Erion and Lee, 2018) with each node's training row count as
// its cover, computed per leaf in a numerically stable form. Along the path to a leaf, each
// distinct feature j has z_j, the fraction of the training rows that follow the path at its splits
// (the product of the child / parent counts), and o_j, 1 if the row follows them all, else 0. The
// leaf adds to feature i
//   value * (o_i - z_i) * integral_0^1 prod_{j != i} ((1 - t) z_j + t o_j) dt,
// its Shapley value: the Shapley weight |S|! (d - |S| - 1)! / d! is the integral of t^|S| (1 -
// t)^(d-|S|-1). The integrand is a polynomial of degree d - 1, so ceil(d / 2) Gauss-Legendre points
// give it exactly. Only products of numbers in [0, 1] are formed: unlike the path extension /
// unwinding of the original algorithm, nothing is divided, which lost all precision on MEDSBoost's
// leaf-wise trees (100+ levels deep).

// Gauss-Legendre nodes and weights on [0, 1] for n points (Newton's method on the Legendre
// polynomial).
void gauss_legendre(int n, std::vector<double>* nodes, std::vector<double>* weights) {
  const double pi = 3.14159265358979323846;
  nodes->assign(n, 0.0);
  weights->assign(n, 0.0);
  for (int i = 0; i < (n + 1) / 2; ++i) {
    double x = std::cos(pi * (i + 0.75) / (n + 0.5)), derivative = 1;
    for (int iteration = 0; iteration < 100; ++iteration) {
      double p1 = 1, p2 = 0;
      for (int j = 1; j <= n; ++j) {
        const double p3 = p2;
        p2 = p1;
        p1 = ((2.0 * j - 1) * x * p2 - (j - 1.0) * p3) / j;
      }
      derivative = n * (x * p1 - p2) / (x * x - 1);
      const double step = p1 / derivative;
      x -= step;
      if (std::abs(step) < 1e-16) break;
    }
    (*nodes)[i] = 0.5 * (1 - x);
    (*nodes)[n - 1 - i] = 0.5 * (1 + x);
    (*weights)[i] = (*weights)[n - 1 - i] = 1.0 / ((1 - x * x) * derivative * derivative);
  }
}

double cover(const Tree& t, int node) {
  return static_cast<double>(node >= 0 ? t.nodes[node].count : t.leaf_count[~node]);
}

// One row's walk of one tree. feats / z / o hold the path's distinct features (indices into
// Model::fids) and their fractions; quad_nodes[q] / quad_weights[q] the q-point rule.
struct ShapWalk {
  const Model& m;
  const Tree& t;
  const int* bins;
  double* phi;
  const std::vector<std::vector<double>>& quad_nodes;
  const std::vector<std::vector<double>>& quad_weights;
  int* feats;
  double *z, *o, *f, *prefix, *acc;

  void leaf(double value, int d) {
    if (d == 0) return;
    const int q = (d + 1) / 2;
    std::fill(acc, acc + d, 0.0);
    for (int k = 0; k < q; ++k) {
      const double x = quad_nodes[q][k], w = quad_weights[q][k];
      prefix[0] = 1;
      for (int j = 0; j < d; ++j) {
        f[j] = (1 - x) * z[j] + x * o[j];
        prefix[j + 1] = prefix[j] * f[j];
      }
      double suffix = 1;
      for (int j = d - 1; j >= 0; --j) {
        acc[j] += w * prefix[j] * suffix;
        suffix *= f[j];
      }
    }
    for (int j = 0; j < d; ++j) phi[feats[j]] += value * (o[j] - z[j]) * acc[j];
  }

  void walk(int node, int d) {
    if (node < 0) {
      leaf(t.leaf_value[~node], d);
      return;
    }
    const Node& n = t.nodes[node];
    const int local = m.fpos[n.feat];
    const int hot = bins[local] <= n.thr ? n.left : n.right;
    int pos = 0;
    while (pos < d && feats[pos] != local) ++pos;
    const double count = static_cast<double>(n.count);
    for (const int child : {n.left, n.right}) {
      const double ratio = cover(t, child) / count, one = child == hot ? 1.0 : 0.0;
      if (pos < d) {  // a feature already on the path: its fractions multiply
        const double z_before = z[pos], o_before = o[pos];
        z[pos] *= ratio;
        o[pos] *= one;
        walk(child, d);
        z[pos] = z_before;
        o[pos] = o_before;
      } else {
        feats[d] = local;
        z[d] = ratio;
        o[d] = one;
        walk(child, d + 1);
      }
    }
  }
};

int tree_depth(const Tree& t, int node) {
  if (node < 0) return 0;
  return 1 + std::max(tree_depth(t, t.nodes[node].left), tree_depth(t, t.nodes[node].right));
}

// ---- Compact training column store and streaming binner
// -------------------------------------------- Training needs, per column, its entries' rows
// (ascending) and bins; never the raw values. Rows are kept either as the caller's int32 CSC
// indices (medsboost_train: the caller holds them anyway) or compressed: per-column deltas as
// LEB128 varints (the first entry of a column absolute), ~1-2 bytes instead of 4, with a skip index
// (byte offset and row of every kSkip-th entry) so loops over a column can be split across threads.
// A Binner builds the compressed store from row shards, so the float matrix never exists whole.

constexpr int64_t kSkip = 256;

inline uint32_t read_varint(const uint8_t*& p) {
  uint32_t v = *p++;
  if (v < 128) return v;
  v &= 127;
  int s = 7;
  uint8_t c;
  do {
    c = *p++;
    v |= static_cast<uint32_t>(c & 127) << s;
    s += 7;
  } while (c & 128);
  return v;
}
inline int varint_len(uint32_t v) {
  int k = 1;
  while (v >= 128) {
    v >>= 7;
    ++k;
  }
  return k;
}
inline uint8_t* write_varint(uint8_t* p, uint32_t v) {
  while (v >= 128) {
    *p++ = static_cast<uint8_t>(v | 128);
    v >>= 7;
  }
  *p++ = static_cast<uint8_t>(v);
  return p;
}

struct ColStore {
  int64_t n = 0, m = 0;
  std::vector<int64_t> ptr;      // first entry of each column (m + 1)
  std::vector<uint8_t> bin;      // bin of each entry (255 = zero bin)
  const int32_t* raw = nullptr;  // uncompressed rows (caller's), or null
  std::vector<uint8_t> bytes;    // compressed rows
  std::vector<int64_t> bpos;     // byte offset of entry k * kSkip
  std::vector<uint32_t> brow;    // row of entry k * kSkip

  int64_t memory_bytes() const {
    return static_cast<int64_t>(ptr.size() * 8 + bin.size() + bytes.size() + bpos.size() * 8 +
                                brow.size() * 4);
  }
  const uint8_t* locate(int64_t j) const {  // varint of entry j
    const uint8_t* p = bytes.data() + bpos[j / kSkip];
    for (int64_t k = j - j % kSkip; k < j; ++k)
      while (*p++ & 128) {
      }
    return p;
  }
  // f(j, row) for the entries [a, b) of one column, a = the column's first entry.
  template <class F>
  void each(int64_t a, int64_t b, F&& f) const {
    if (a >= b) return;
    if (raw) {
      for (int64_t j = a; j < b; ++j) f(j, static_cast<int64_t>(raw[j]));
      return;
    }
    const uint8_t* p = locate(a);
    int64_t r = read_varint(p);
    f(a, r);
    for (int64_t j = a + 1; j < b; ++j) {
      r += read_varint(p);
      f(j, r);
    }
  }
  // Same, split over threads when par (f must be safe to call concurrently for different entries).
  template <class F>
  void each_par(int64_t a, int64_t b, bool par, F&& f) const {
    if (a >= b) return;
    if (raw) {
#pragma omp parallel for schedule(static) if (par)
      for (int64_t j = a; j < b; ++j) f(j, static_cast<int64_t>(raw[j]));
      return;
    }
    if (!par || b - a <= 4 * kSkip) {
      each(a, b, f);
      return;
    }
    const int64_t k0 = a / kSkip, k1 = (b - 1) / kSkip;
#pragma omp parallel for schedule(static)
    for (int64_t k = k0; k <= k1; ++k) {
      const int64_t s = std::max(a, k * kSkip), e = std::min(b, (k + 1) * kSkip);
      const uint8_t* p;
      int64_t r;
      if (s == a) {
        p = locate(a);
        r = read_varint(p);
      } else {
        p = bytes.data() + bpos[k];
        read_varint(p);
        r = brow[k];
      }
      f(s, r);
      for (int64_t j = s + 1; j < e; ++j) {
        r += read_varint(p);
        f(j, r);
      }
    }
  }
  struct Cursor {  // sequential walk of one column: row of entry j while j < je
    const uint8_t* p = nullptr;
    int64_t j = 0, je = 0, row = 0;
  };
  Cursor cursor(int64_t a, int64_t b) const {
    Cursor c;
    c.j = a;
    c.je = b;
    if (a < b) {
      if (raw) {
        c.row = raw[a];
      } else {
        c.p = locate(a);
        c.row = read_varint(c.p);
      }
    }
    return c;
  }
  void next(Cursor& c) const {
    if (++c.j < c.je) c.row = raw ? raw[c.j] : c.row + read_varint(c.p);
  }
  // Skip index from the column byte starts.
  void build_index(const std::vector<int64_t>& cbyte) {
    const int64_t E = ptr[m], nb = (E + kSkip - 1) / kSkip;
    bpos.assign(nb + 1, 0);
    brow.assign(nb + 1, 0);
#pragma omp parallel for schedule(dynamic, 1024)
    for (int64_t c = 0; c < m; ++c) {
      const uint8_t* p = bytes.data() + cbyte[c];
      int64_t r = 0;
      for (int64_t j = ptr[c]; j < ptr[c + 1]; ++j) {
        const uint8_t* q = p;
        const uint32_t v = read_varint(p);
        r = j == ptr[c] ? v : r + v;
        if (j % kSkip == 0) {
          bpos[j / kSkip] = q - bytes.data();
          brow[j / kSkip] = static_cast<uint32_t>(r);
        }
      }
    }
  }
};

// Streaming binner: add() row shards (CSC, local rows) in order, then finish() -> ColStore + bins
// per column. A column buffers its first values (rows, floats) until it has sample_k of them; its
// bins are then made from those values (exactly as from all of them when the column has fewer than
// sample_k non-zero values in total) and every later value is binned on arrival. A frozen binner
// (evaluation rows) uses given bins and keeps only non-zero-bin entries.
struct Binner {
  int64_t m = 0, n = 0, sample_k = 4096, nnz_in = 0;
  int max_bin = 15, threads = 1;
  bool frozen = false, done = false;
  std::vector<Feat> feats;
  std::vector<uint8_t> settled;
  std::vector<std::vector<uint32_t>> buf_row;
  std::vector<std::vector<float>> buf_val;
  struct Block {  // one add(): entries of the columns that have some, in column order
    std::vector<int32_t> cols;
    std::vector<int64_t> eoff, boff;    // entry / byte offsets per listed column (+1)
    std::vector<uint32_t> first, last;  // first / last row per listed column
    std::vector<uint8_t> bytes, bins;
  };
  std::vector<Block> blocks;
  ColStore st;
  double t_add = 0, t_finish = 0;

  Binner(int64_t m_cols, int max_bin_, int64_t sample_k_, int threads_)
      : m(m_cols),
        sample_k(std::max<int64_t>(1, sample_k_)),
        max_bin(std::min(255, max_bin_)),
        threads(std::max(1, threads_)),
        feats(m_cols),
        settled(m_cols, 0),
        buf_row(m_cols),
        buf_val(m_cols) {}
  Binner(const Binner& train, int threads_)  // frozen: the bins of a finished training binner
      : m(train.m),
        max_bin(train.max_bin),
        threads(std::max(1, threads_)),
        frozen(true),
        feats(train.feats),
        settled(train.m, 1) {}

  int bin_of_value(int64_t c, float v) const {
    const Feat& f = feats[c];
    if (f.nbin < 2) return 255;
    const int k = to_bin(f, v);
    return k == f.zero_bin ? 255 : k;
  }

  // Gap from the previous row of a column (the row itself for its first entry).
  static uint32_t row_gap(int64_t* prev, int64_t r) {
    const int64_t g = *prev < 0 ? r : r - *prev;
    *prev = r;
    return static_cast<uint32_t>(g);
  }

  // Appends the entries of the columns in `cols` as one block. entries(c, f) calls f(row, value)
  // for each of column c's entries, global rows ascending; it is called twice (sizes, then
  // contents).
  template <class Entries>
  void make_block(const std::vector<int32_t>& cols, Entries&& entries) {
    Block b;
    b.cols = cols;
    const int64_t L = static_cast<int64_t>(cols.size());
    std::vector<int64_t> ce(L, 0), cbz(L, 0);
#pragma omp parallel for schedule(dynamic, 256)
    for (int64_t i = 0; i < L; ++i) {
      int64_t prev = -1;
      entries(cols[i], [&](int64_t r, float) {
        cbz[i] += varint_len(row_gap(&prev, r));
        ++ce[i];
      });
    }
    b.eoff.assign(L + 1, 0);
    b.boff.assign(L + 1, 0);
    for (int64_t i = 0; i < L; ++i) {
      b.eoff[i + 1] = b.eoff[i] + ce[i];
      b.boff[i + 1] = b.boff[i] + cbz[i];
    }
    b.first.assign(L, 0);
    b.last.assign(L, 0);
    b.bytes.resize(b.boff[L]);
    b.bins.resize(b.eoff[L]);
#pragma omp parallel for schedule(dynamic, 256)
    for (int64_t i = 0; i < L; ++i) {
      const int64_t c = cols[i];
      uint8_t* pb = b.bytes.data() + b.boff[i];
      uint8_t* bins = b.bins.data() + b.eoff[i];
      int64_t prev = -1;
      entries(c, [&](int64_t r, float v) {
        if (prev < 0) b.first[i] = static_cast<uint32_t>(r);
        pb = write_varint(pb, row_gap(&prev, r));
        *bins++ = static_cast<uint8_t>(bin_of_value(c, v));
      });
      b.last[i] = static_cast<uint32_t>(prev < 0 ? 0 : prev);
    }
    blocks.push_back(std::move(b));
  }

  void free_buffer(int64_t c) {
    std::vector<uint32_t>().swap(buf_row[c]);
    std::vector<float>().swap(buf_val[c]);
  }

  void add(int64_t rows, const int64_t* ptr, const int32_t* idx, const float* val) {
    if (done) throw std::logic_error("medsboost binner: add() after finish()");
    if (n + rows > std::numeric_limits<int32_t>::max())
      throw std::length_error("medsboost supports at most 2147483647 rows");
    auto t0 = Clock::now();
    omp_set_num_threads(threads);
    const int64_t base = n;
    // 1. Unsettled columns buffer their values; those reaching sample_k get bins now.
    std::vector<uint8_t> now(m, 0);  // 1: settled by this shard (emit its buffer)
    if (!frozen) {
#pragma omp parallel for schedule(dynamic, 1024)
      for (int64_t c = 0; c < m; ++c) {
        if (settled[c] || ptr[c + 1] == ptr[c]) continue;
        for (int64_t j = ptr[c]; j < ptr[c + 1]; ++j)
          if (val[j] != 0.0f) {
            buf_row[c].push_back(static_cast<uint32_t>(base + idx[j]));
            buf_val[c].push_back(val[j]);
          }
        if (static_cast<int64_t>(buf_val[c].size()) >= sample_k) {
          std::vector<float> v(buf_val[c]);
          make_bins(v, max_bin, &feats[c]);
          settled[c] = 1;
          now[c] = 1;
        }
      }
    }
    std::vector<int32_t> cols;
    for (int64_t c = 0; c < m; ++c)
      if (now[c] || (settled[c] && ptr[c + 1] > ptr[c])) cols.push_back(static_cast<int32_t>(c));
    // 2. One block: the buffered entries of the columns settled now, the shard's entries of the
    // columns settled before (frozen: only the entries outside the zero bin).
    make_block(cols, [&](int64_t c, auto&& f) {
      if (now[c]) {
        for (size_t q = 0; q < buf_row[c].size(); ++q) f(buf_row[c][q], buf_val[c][q]);
        return;
      }
      for (int64_t j = ptr[c]; j < ptr[c + 1]; ++j)
        if (val[j] != 0.0f && (!frozen || bin_of_value(c, val[j]) != 255)) f(base + idx[j], val[j]);
    });
    for (int32_t c : cols)
      if (now[c]) free_buffer(c);
    n += rows;
    nnz_in += ptr[m];
    t_add += secs(t0);
  }

  void finish() {
    if (done) return;
    auto t0 = Clock::now();
    omp_set_num_threads(threads);
    // 1. Columns still buffering: bins from all their values, entries as a last block.
    if (!frozen) {
      std::vector<int32_t> cols;
      for (int64_t c = 0; c < m; ++c) {
        if (settled[c]) continue;
        if (buf_val[c].empty()) {
          set_unusable(&feats[c]);
        } else {
          cols.push_back(static_cast<int32_t>(c));
        }
      }
#pragma omp parallel for schedule(dynamic, 256)
      for (int64_t i = 0; i < static_cast<int64_t>(cols.size()); ++i) {
        std::vector<float> v(buf_val[cols[i]]);
        make_bins(v, max_bin, &feats[cols[i]]);
      }
      make_block(cols, [&](int64_t c, auto&& f) {
        for (size_t q = 0; q < buf_row[c].size(); ++q) f(buf_row[c][q], buf_val[c][q]);
      });
      for (int64_t c = 0; c < m; ++c) settled[c] = 1;
    }
    std::vector<std::vector<uint32_t>>().swap(buf_row);
    std::vector<std::vector<float>>().swap(buf_val);
    // 2. Merge the blocks column by column: a block's first row per column becomes a delta from the
    // column's last row in the previous blocks. Each block is freed once copied.
    st.n = n;
    st.m = m;
    std::vector<int64_t> cnt(m + 1, 0), cbytes(m, 0);
    std::vector<int64_t> last(m, -1);
    for (const Block& b : blocks) {
      const int64_t L = static_cast<int64_t>(b.cols.size());
#pragma omp parallel for schedule(static)
      for (int64_t i = 0; i < L; ++i) {
        const int c = b.cols[i];
        const int64_t ne = b.eoff[i + 1] - b.eoff[i];
        if (ne == 0) continue;
        cnt[c] += ne;
        cbytes[c] +=
            b.boff[i + 1] - b.boff[i] - varint_len(b.first[i]) +
            varint_len(static_cast<uint32_t>(last[c] < 0 ? b.first[i] : b.first[i] - last[c]));
        last[c] = b.last[i];
      }
    }
    st.ptr.assign(m + 1, 0);
    std::vector<int64_t> cbyte(m + 1, 0);
    for (int64_t c = 0; c < m; ++c) {
      st.ptr[c + 1] = st.ptr[c] + cnt[c];
      cbyte[c + 1] = cbyte[c] + cbytes[c];
    }
    st.bin.resize(st.ptr[m]);
    st.bytes.resize(cbyte[m]);
    std::vector<int64_t> ecur(st.ptr.begin(), st.ptr.end() - 1),
        bcur(cbyte.begin(), cbyte.end() - 1);
    std::fill(last.begin(), last.end(), -1);
    for (Block& b : blocks) {
      const int64_t L = static_cast<int64_t>(b.cols.size());
#pragma omp parallel for schedule(dynamic, 256)
      for (int64_t i = 0; i < L; ++i) {
        const int c = b.cols[i];
        const int64_t ne = b.eoff[i + 1] - b.eoff[i];
        if (ne == 0) continue;
        const uint8_t* src = b.bytes.data() + b.boff[i];
        const uint8_t* src_end = b.bytes.data() + b.boff[i + 1];
        const uint8_t* rest = src;
        read_varint(rest);
        uint8_t* dst = st.bytes.data() + bcur[c];
        dst = write_varint(dst,
                           static_cast<uint32_t>(last[c] < 0 ? b.first[i] : b.first[i] - last[c]));
        std::memcpy(dst, rest, src_end - rest);
        dst += src_end - rest;
        bcur[c] = dst - st.bytes.data();
        std::memcpy(st.bin.data() + ecur[c], b.bins.data() + b.eoff[i], ne);
        ecur[c] += ne;
        last[c] = b.last[i];
      }
      b = Block();  // frees the block's buffers
    }
    std::vector<Block>().swap(blocks);
    st.build_index(cbyte);
    done = true;
    t_finish += secs(t0);
  }

  // Evaluation rows as ColBins (int32 rows, non-zero-bin entries only).
  ColBins to_colbins() const {
    ColBins cb;
    cb.n = st.n;
    cb.ptr = st.ptr;
    cb.row.resize(st.ptr[m]);
    cb.bin.assign(st.bin.begin(), st.bin.end());
#pragma omp parallel for schedule(dynamic, 1024)
    for (int64_t c = 0; c < m; ++c)
      st.each(st.ptr[c], st.ptr[c + 1],
              [&](int64_t j, int64_t r) { cb.row[j] = static_cast<int32_t>(r); });
    cb.dense_of.assign(m, -1);
    cb.max_dense = (int64_t{256} << 20) / std::max<int64_t>(cb.n, 1);
    return cb;
  }
};

struct TrainData {
  int64_t n = 0, m = 0, kept = 0;
  std::vector<Feat> feats;
  ColStore st;
  ColBins tu, ho;
};

// An evaluation split without rows (training without held-out rows).
ColBins no_rows(int64_t m) {
  ColBins cb;
  cb.ptr.assign(m + 1, 0);
  cb.dense_of.assign(m, -1);
  return cb;
}

// Training data for some rows of a finished training binner, which is left unchanged (ensemble
// members share it): rows `fit` (ascending) become the training store, renumbered 0..nf - 1, rows
// `stop` (ascending) the evaluation rows. Costs one re-encoded copy of the fit rows' entries.
TrainData subset_rows(const Binner& B, const int64_t* fit, int64_t nf, const int64_t* stop,
                      int64_t ns) {
  const ColStore& S = B.st;
  const int64_t m = B.m, n = B.n;
  std::vector<int32_t> to_fit(n, -1), to_stop(n, -1);  // a row's new index in each part, or -1
  auto index = [&](const int64_t* rows, int64_t k, std::vector<int32_t>& to, const char* part) {
    for (int64_t i = 0; i < k; ++i) {
      if (rows[i] < 0 || rows[i] >= n || (i > 0 && rows[i] <= rows[i - 1]) || to_fit[rows[i]] >= 0)
        throw std::invalid_argument(std::string("medsboost: the ") + part +
                                    " rows must be ascending, in range and not fit rows");
      to[rows[i]] = static_cast<int32_t>(i);
    }
  };
  index(fit, nf, to_fit, "fit");
  index(stop, ns, to_stop, "stop");
  TrainData D;
  D.n = nf;
  D.m = m;
  D.feats = B.feats;
  ColStore& st = D.st;
  ColBins& tu = D.tu;
  st.n = nf;
  st.m = m;
  tu.n = ns;
  // 1. Per column: training entries and their bytes; evaluation entries outside the zero bin.
  std::vector<int64_t> ne(m, 0), nb(m, 0), nt(m, 0);
#pragma omp parallel for schedule(dynamic, 1024)
  for (int64_t c = 0; c < m; ++c) {
    int64_t prev = -1;
    S.each(S.ptr[c], S.ptr[c + 1], [&](int64_t j, int64_t r) {
      if (to_fit[r] >= 0) {
        nb[c] += varint_len(Binner::row_gap(&prev, to_fit[r]));
        ++ne[c];
      } else if (to_stop[r] >= 0 && S.bin[j] != 255) {
        ++nt[c];
      }
    });
  }
  st.ptr.assign(m + 1, 0);
  tu.ptr.assign(m + 1, 0);
  std::vector<int64_t> cbyte(m + 1, 0);
  for (int64_t c = 0; c < m; ++c) {
    st.ptr[c + 1] = st.ptr[c] + ne[c];
    cbyte[c + 1] = cbyte[c] + nb[c];
    tu.ptr[c + 1] = tu.ptr[c] + nt[c];
  }
  st.bin.resize(st.ptr[m]);
  st.bytes.resize(cbyte[m]);
  tu.row.resize(tu.ptr[m]);
  tu.bin.resize(tu.ptr[m]);
  // 2. Copy the entries.
  int64_t kept = 0;
#pragma omp parallel for schedule(dynamic, 1024) reduction(+ : kept)
  for (int64_t c = 0; c < m; ++c) {
    uint8_t* pb = st.bytes.data() + cbyte[c];
    int64_t e = st.ptr[c], t = tu.ptr[c], prev = -1, k = 0;
    S.each(S.ptr[c], S.ptr[c + 1], [&](int64_t j, int64_t r) {
      if (to_fit[r] >= 0) {
        pb = write_varint(pb, Binner::row_gap(&prev, to_fit[r]));
        st.bin[e++] = S.bin[j];
        k += S.bin[j] != 255;
      } else if (to_stop[r] >= 0 && S.bin[j] != 255) {
        tu.row[t] = to_stop[r];
        tu.bin[t++] = S.bin[j];
      }
    });
    kept += k;
  }
  st.build_index(cbyte);
  tu.dense_of.assign(m, -1);
  tu.max_dense = (int64_t{256} << 20) / std::max<int64_t>(ns, 1);
  D.ho = no_rows(m);
  D.kept = kept;
  return D;
}

}  // namespace

namespace {
thread_local std::string last_error;  // message of the last failed C call on this thread

// Runs f() for a C entry point: a C++ exception becomes `fail`, with its message in
// medsboost_last_error, instead of crossing the C ABI.
template <class R, class F>
R c_call(R fail, F&& f) {
  last_error.clear();
  try {
    return f();
  } catch (const std::exception& e) {
    last_error = e.what();
  } catch (...) {
    last_error = "unknown error";
  }
  return fail;
}
}  // namespace

extern "C" {

// Message of the last failed medsboost_* call on this thread ("" if none).
const char* medsboost_last_error() { return last_error.c_str(); }

}  // extern "C"

static void* train_impl(TrainData& D, const float* y, const float* y_tun, const int32_t* slot_of,
                        const double* params, double* out_tun, double* out_held, double* info);

// Training data from float CSC (medsboost_train): bins from all non-zero training values; the store
// keeps the caller's row indices (no copy).
static TrainData prepare_csc(int64_t n, int64_t m_cols, const int64_t* csc_ptr,
                             const int32_t* csc_idx, const float* csc_val, int64_t n_tun,
                             const int64_t* tun_ptr, const int32_t* tun_idx, const float* tun_val,
                             int64_t n_held, const int64_t* held_ptr, const int32_t* held_idx,
                             const float* held_val, const double* params, double* info) {
  const int threads = static_cast<int>(params[0]);
  const int max_bin = std::min(255, static_cast<int>(params[1]));
  omp_set_num_threads(threads);
  TrainData D;
  D.n = n;
  D.m = m_cols;
  D.st.n = n;
  D.st.m = m_cols;
  D.st.ptr.assign(csc_ptr, csc_ptr + m_cols + 1);
  D.st.raw = csc_idx;
  // 1. Bins per column (parallel), from the non-zero training values; then the column's training
  // entries are binned while it is in cache (255 = zero bin).
  auto t0 = Clock::now();
  D.st.bin.resize(csc_ptr[m_cols]);
  std::vector<Feat>& feats = D.feats;
  feats.resize(m_cols);
  uint8_t* col_bins = D.st.bin.data();
  int64_t kept = 0;
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : kept)
  for (int64_t c = 0; c < m_cols; ++c) {
    std::vector<float> v;
    v.reserve(csc_ptr[c + 1] - csc_ptr[c]);
    for (int64_t j = csc_ptr[c]; j < csc_ptr[c + 1]; ++j)
      if (csc_val[j] != 0.0f) v.push_back(csc_val[j]);
    if (v.empty()) {
      set_unusable(&feats[c]);
    } else {
      make_bins(v, max_bin, &feats[c]);
    }
    const Feat& fc = feats[c];
    for (int64_t j = csc_ptr[c]; j < csc_ptr[c + 1]; ++j) {
      const int k = fc.nbin >= 2 ? to_bin(fc, csc_val[j]) : fc.zero_bin;
      col_bins[j] = (k == fc.zero_bin) ? 255 : static_cast<uint8_t>(k);
      kept += k != fc.zero_bin;
    }
  }
  info[2] = secs(t0);

  // 2. Tuning / held-out bins (column-major, non-zero-bin entries only).
  t0 = Clock::now();
  D.tu = bin_csr_cols(n_tun, m_cols, tun_ptr, tun_idx, tun_val, feats, threads);
  D.ho = bin_csr_cols(n_held, m_cols, held_ptr, held_idx, held_val, feats, threads);
  info[3] = secs(t0);

  D.kept = kept;
  return D;
}

extern "C" {

// Trains a model; returns null (message in medsboost_last_error) instead of letting a C++ exception
// cross the C ABI. Exceptions are only thrown outside OpenMP regions.
void* medsboost_train(int64_t n, int64_t m_cols, const int64_t* csc_ptr, const int32_t* csc_idx,
                      const float* csc_val, const float* y, int64_t n_tun, const int64_t* tun_ptr,
                      const int32_t* tun_idx, const float* tun_val, const float* y_tun,
                      int64_t n_held, const int64_t* held_ptr, const int32_t* held_idx,
                      const float* held_val, const int32_t* slot_of, const double* params,
                      double* out_tun, double* out_held, double* info) {
  return c_call<void*>(nullptr, [&] {
    TrainData D = prepare_csc(n, m_cols, csc_ptr, csc_idx, csc_val, n_tun, tun_ptr, tun_idx,
                              tun_val, n_held, held_ptr, held_idx, held_val, params, info);
    return train_impl(D, y, y_tun, slot_of, params, out_tun, out_held, info);
  });
}

}  // extern "C"

// params: [0] threads, [1] max_bin, [2] num_leaves, [3] min_child_samples, [4] lambda_l2,
//         [5] learning_rate, [6] bagging_fraction, [7] max_rounds, [8] early_stopping, [9] seed,
//         [10] min_sum_hessian, [11] slot_k, [12] refresh, [13] layout memory budget in bytes
//         (<= 0: no limit), [14] layouts,
//         [15] goss_top, [16] goss_other, [17] precision (0: single, 1: double histograms)
// info out: [0] best_iter, [1] trees, [2] t_bins, [3] t_rowbins, [4] t_trees_total, [5] t_subset,
//           [6] t_grow, [7] t_score, [8] train_rows_nnz_kept, [9] t_root, [10] t_partition,
//           [11] t_big_splits, [12] t_small_splits, [13] n_big, [14] n_small, [15] layout builds
template <class HB>
static void* train_t(TrainData& D, const float* y, const float* y_tun, const int32_t* slot_of,
                     const double* params, double* out_tun, double* out_held, double* info) {
  using GHValue = decltype(HB::g);
  const int threads = static_cast<int>(params[0]);
  const int max_bin = std::min(255, static_cast<int>(params[1]));
  const int num_leaves = static_cast<int>(params[2]);
  const int64_t min_child = static_cast<int64_t>(params[3]);
  const double lambda = params[4], lr = params[5], bag = params[6];
  const int max_rounds = static_cast<int>(params[7]), patience = static_cast<int>(params[8]);
  const uint64_t seed = static_cast<uint64_t>(params[9]);
  const double min_hess = params[10];
  const int slot_k = std::max(1, static_cast<int>(params[11]));
  const int refresh = std::max(1, static_cast<int>(params[12]));  // trees per feature sample
  const double goss_top = params[15],
               goss_other = params[16];  // GOSS row sampling (goss_top = 0: bagging)
  int n_layouts =
      std::max(0, static_cast<int>(params[14]));  // precomputed layouts (0 = sample per refresh)
  // Bytes the built layouts may take together (<= 0: no limit). Layouts are built when first drawn
  // and, past the budget, the least recently used ones are freed and rebuilt when drawn again: the
  // same layouts and draws as building them all up front, so the same model, in bounded memory.
  const double layout_budget = params[13];
  omp_set_num_threads(threads);

  // Training data: bins per column, the training column store and the evaluation rows' bins.
  const int64_t n = D.n, m_cols = D.m, n_tun = D.tu.n, n_held = D.ho.n;
  std::vector<Feat>& feats = D.feats;
  ColBins& tu = D.tu;
  ColBins& ho = D.ho;
  const ColStore& st = D.st;
  const int64_t* csc_ptr = st.ptr.data();
  const uint8_t* col_bins = st.bin.data();
  (void)max_bin;
  info[8] = static_cast<double>(D.kept);

  // Slots: usable features grouped by slot; slot -1 = always used.
  std::vector<int> always;
  std::vector<std::vector<int>> slots;
  {
    std::vector<int> slot_index;
    int max_slot = -1;
    for (int64_t c = 0; c < m_cols; ++c) max_slot = std::max(max_slot, slot_of[c]);
    slot_index.assign(max_slot + 1, -1);
    for (int64_t c = 0; c < m_cols; ++c) {
      if (feats[c].nbin < 2) continue;
      const int s = slot_of[c];
      if (s < 0) {
        always.push_back(static_cast<int>(c));
      } else {
        if (slot_index[s] < 0) {
          slot_index[s] = static_cast<int>(slots.size());
          slots.emplace_back();
        }
        slots[slot_index[s]].push_back(static_cast<int>(c));
      }
    }
  }
  // With one usable column per slot (e.g. no slots given) every layout is the same: build only one
  // instead of n_layouts identical copies of the data.
  if (n_layouts > 1 && std::all_of(slots.begin(), slots.end(),
                                   [](const std::vector<int>& s) { return s.size() == 1; }))
    n_layouts = 1;

  // Boosting state.
  double pos = 0;
  for (int64_t i = 0; i < n; ++i) pos += y[i];
  const double p0 = std::min(std::max(pos / n, 1e-12), 1 - 1e-12);
  const double init = std::log(p0 / (1 - p0));
  std::vector<double> score(n, init), s_tun(n_tun, init), s_held(n_held, init);
  std::vector<double> best_tun(s_tun), best_held(s_held);
  // Early stopping keeps the best of trees 1, 2, ... as LightGBM does: the constant model is not a
  // candidate (with aggressive settings on rare outcomes every tree can be worse than it on
  // log-loss while still ranking well).
  double best_loss = std::numeric_limits<double>::infinity();
  int best_iter = 0, trees = 0;
  std::vector<Tree> all_trees;
  std::mt19937_64 rng(seed);
  std::vector<double> g(n), h(n);
  std::vector<GHValue> gh(2 * n);  // interleaved (g, h), read by every histogram pass
  std::vector<int> used, loc(m_cols, -1);
  std::vector<int64_t> off, sp;
  std::vector<uint16_t> sv;  // row-major entries: bin id local to its chunk (bin - off[cf[c]])
  int L = 0;
  int64_t total_bins = 0;
  std::vector<uint8_t> flag(n, 0);
  std::vector<uint8_t> in_bag(n, 0);
  std::vector<uint8_t> dir;  // partition scratch: 1 = left
  // Dense per-row bins (255 = zero bin) of features split on more than once, filled on their second
  // split and reused by later splits on them (any tree): a split's partition is then one lookup per
  // row. Many features are split on only once; admitting on reuse keeps the memory cap for the
  // rest.
  constexpr int64_t kDenseBytes = int64_t{256} << 20;
  const int64_t max_dense = std::min<int64_t>(m_cols, kDenseBytes / std::max<int64_t>(n, 1));
  std::vector<int32_t> dense_of(m_cols, -1);
  std::vector<uint8_t> split_before(m_cols, 0);
  std::vector<std::vector<uint8_t>> dense;
  int NC = threads;                // chunks in the current layout (cf.size() - 1)
  std::vector<int> cf(NC + 1, 0);  // chunk c covers local features [cf[c], cf[c+1])
  // Row chunk offsets: rel[c*n + r] = first entry of row r in chunk c, relative to the row's start
  // sp[r] (c = NC: the row's length). 16-bit when every row of the layout has fewer than 65536
  // entries (always when the layout has fewer than 65536 columns), else 32-bit; offsets are never
  // absolute, so a layout's size is not limited.
  std::vector<uint16_t> rel16;
  std::vector<uint32_t> rel32;
  bool wide = false;
  struct RowSlices {  // row r's entries of one chunk: sv[beg(r), end(r))
    const int64_t* sp;
    const uint16_t *b16, *e16;
    const uint32_t *b32, *e32;
    bool wide;
    int64_t beg(int64_t i) const {
      return sp[i] + (wide ? static_cast<int64_t>(b32[i]) : static_cast<int64_t>(b16[i]));
    }
    int64_t end(int64_t i) const {
      return sp[i] + (wide ? static_cast<int64_t>(e32[i]) : static_cast<int64_t>(e16[i]));
    }
    void prefetch(int64_t i) const {
      MEDSBOOST_PREFETCH(sp + i);
      if (wide) {
        MEDSBOOST_PREFETCH(b32 + i);
        MEDSBOOST_PREFETCH(e32 + i);
      } else {
        MEDSBOOST_PREFETCH(b16 + i);
        MEDSBOOST_PREFETCH(e16 + i);
      }
    }
  };
  auto slices = [&](int c) {
    RowSlices rs{sp.data(), nullptr, nullptr, nullptr, nullptr, wide};
    const size_t o = static_cast<size_t>(c) * n;
    if (wide) {
      rs.b32 = rel32.data() + o;
      rs.e32 = rs.b32 + n;
    } else {
      rs.b16 = rel16.data() + o;
      rs.e16 = rs.b16 + n;
    }
    return rs;
  };
  double t_subset = 0, t_grow = 0, t_score = 0, t_root = 0, t_part = 0, t_big = 0, t_small = 0;
  int64_t n_big = 0, n_small = 0;
  auto t_trees = Clock::now();
  std::vector<HBVec<HB>> pool;  // histogram buffers, reused across splits and trees

  struct Layout {
    std::vector<int> used, loc, cf;
    std::vector<int64_t> off, sp;
    std::vector<uint16_t> sv;
    std::vector<uint16_t> rel16;
    std::vector<uint32_t> rel32;
    bool wide = false;
    int L = 0;
    int64_t total_bins = 0;
  };
  std::vector<Layout> layouts;
  std::vector<std::vector<int>> layout_cols;       // each layout's columns, drawn up front
  std::vector<int64_t> layout_bytes, layout_last;  // built size (0: not built), last tree used
  int64_t built_bytes = 0, n_builds = 0;
  int cur_layout = -1;
  auto swap_with = [&](Layout& lay) {
    used.swap(lay.used);
    loc.swap(lay.loc);
    cf.swap(lay.cf);
    off.swap(lay.off);
    sp.swap(lay.sp);
    sv.swap(lay.sv);
    rel16.swap(lay.rel16);
    rel32.swap(lay.rel32);
    std::swap(wide, lay.wide);
    NC = std::max<int>(1, static_cast<int>(cf.size()) - 1);
    std::swap(L, lay.L);
    std::swap(total_bins, lay.total_bins);
  };
  // Bytes held by the current layout's buffers.
  auto current_bytes = [&]() -> int64_t {
    return static_cast<int64_t>(sizeof(int) * (used.capacity() + loc.capacity() + cf.capacity()) +
                                sizeof(int64_t) * (off.capacity() + sp.capacity()) +
                                sizeof(uint16_t) * (sv.capacity() + rel16.capacity()) +
                                sizeof(uint32_t) * rel32.capacity());
  };
  // Subset (sp, sv), chunks (cf) and row chunk offsets (rel16 / rel32) for `used`.
  auto build_current = [&]() {
    L = static_cast<int>(used.size());
    std::fill(loc.begin(), loc.end(), -1);
    off.assign(L + 1, 0);
    for (int l = 0; l < L; ++l) {
      loc[used[l]] = l;
      off[l + 1] = off[l] + feats[used[l]].nbin;
    }
    total_bins = off[L];
    // Chunks: one per thread, balanced by non-zeros, plus a cut wherever a chunk would exceed 65535
    // bins (sv ids are 16-bit and local to their chunk).
    const int T = threads;
    int64_t tot = 0;
    for (int l = 0; l < L; ++l) tot += csc_ptr[used[l] + 1] - csc_ptr[used[l]];
    cf.assign(1, 0);
    {
      int64_t acc = 0;
      int t = 1;
      for (int l = 0; l < L; ++l) {
        if (off[l + 1] - off[cf.back()] > 65535) cf.push_back(l);
        acc += csc_ptr[used[l] + 1] - csc_ptr[used[l]];
        while (t < T && acc >= tot * t / T) {
          cf.push_back(l + 1);
          ++t;
        }
      }
      while (t++ < T) cf.push_back(L);
      if (cf.back() != L) cf.push_back(L);
    }
    NC = static_cast<int>(cf.size()) - 1;
    // Per-(chunk, row) entry counts, turned in place into offsets relative to the row's start
    // (table NC: the row's length), then row starts (sp); entries ascend by local feature within
    // each row. The counters are the offset table itself: 16-bit when the layout has fewer than
    // 65536 columns (a row has at most one entry per column, so nothing can overflow), else 32-bit,
    // narrowed to 16-bit when the longest row allows.
    const size_t tn = static_cast<size_t>(NC + 1) * n;
    auto count_into = [&](auto* T) {
      using U = std::remove_reference_t<decltype(*T)>;
      // A local copy: clang does not capture an enclosing function's local used only in a lambda
      // nested in this generic lambda's OpenMP region.
      const uint8_t* bins = col_bins;
#pragma omp parallel for schedule(dynamic, 1)
      for (int c = 0; c < NC; ++c) {
        U* ct = T + static_cast<size_t>(c) * n;
        for (int l = cf[c]; l < cf[c + 1]; ++l)
          st.each(csc_ptr[used[l]], csc_ptr[used[l] + 1], [&](int64_t j, int64_t r) {
            if (bins[j] != 255) ++ct[r];
          });
      }
#pragma omp parallel for schedule(static)
      for (int64_t r = 0; r < n; ++r) {
        int64_t rt = 0;
        for (int c = 0; c < NC; ++c) {
          const int64_t v = T[static_cast<size_t>(c) * n + r];
          T[static_cast<size_t>(c) * n + r] = static_cast<U>(rt);
          rt += v;
        }
        T[static_cast<size_t>(NC) * n + r] = static_cast<U>(rt);
      }
    };
    std::vector<uint16_t>().swap(rel16);
    std::vector<uint32_t>().swap(rel32);
    if (L < 65536) {
      rel16.resize(tn);
      count_into(rel16.data());
      wide = false;
    } else {
      rel32.resize(tn);
      count_into(rel32.data());
      int64_t longest = 0;
      for (int64_t r = 0; r < n; ++r)
        longest = std::max<int64_t>(longest, rel32[static_cast<size_t>(NC) * n + r]);
      wide = longest >= 65536;
      if (!wide) {
        rel16.resize(tn);
#pragma omp parallel for schedule(static)
        for (int64_t k = 0; k < static_cast<int64_t>(tn); ++k)
          rel16[k] = static_cast<uint16_t>(rel32[k]);
        std::vector<uint32_t>().swap(rel32);
      }
    }
    sp.assign(n + 1, 0);
    for (int64_t r = 0; r < n; ++r)
      sp[r + 1] = sp[r] + (wide ? static_cast<int64_t>(rel32[static_cast<size_t>(NC) * n + r])
                                : static_cast<int64_t>(rel16[static_cast<size_t>(NC) * n + r]));
    sv.resize(sp[n]);
    auto scatter = [&](auto* T) {
#pragma omp parallel for schedule(dynamic, 1)
      for (int c = 0; c < NC; ++c) {
        // Row-blocked scatter: walk the chunk's columns block by block (columns are sorted by row),
        // so writes stay within a cache-sized window of sv. Table c is the chunk's write cursor.
        auto* pt = T + static_cast<size_t>(c) * n;
        const int la = cf[c], lb = cf[c + 1];
        const int64_t base = off[la];
        std::vector<ColStore::Cursor> cur(lb - la);
        for (int l = la; l < lb; ++l)
          cur[l - la] = st.cursor(csc_ptr[used[l]], csc_ptr[used[l] + 1]);
        constexpr int64_t kRowBlock = 1024;
        for (int64_t r0 = 0; r0 < n; r0 += kRowBlock) {
          const int64_t r1 = std::min(n, r0 + kRowBlock);
          for (int l = la; l < lb; ++l) {
            ColStore::Cursor& cu = cur[l - la];
            for (; cu.j < cu.je && cu.row < r1; st.next(cu))
              if (col_bins[cu.j] != 255) {
                const int64_t r = cu.row;
                sv[sp[r] + pt[r]++] = static_cast<uint16_t>(off[l] - base + col_bins[cu.j]);
              }
          }
        }
      }
      // Each cursor table now holds the next chunk's starts: shift the tables back by one chunk
      // (table NC, the row lengths, gets table NC - 1, which now holds them too).
      std::memmove(T + n, T, sizeof(*T) * static_cast<size_t>(NC) * n);
      std::fill(T, T + n, 0);
    };
    if (wide)
      scatter(rel32.data());
    else
      scatter(rel16.data());
  };
  for (int it = 0; it < max_rounds; ++it) {
    auto ts = Clock::now();
    // Gradients.
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
      const double p = 1.0 / (1.0 + std::exp(-score[i]));
      g[i] = p - y[i];
      h[i] = std::max(p * (1 - p), 1e-16);
      gh[2 * i] = g[i];
      gh[2 * i + 1] = h[i];
    }
    // Row sampling: GOSS (top |gradient| rows + a reweighted random share of the rest) or bagging
    // (selection sampling). Rows stay in ascending order.
    std::vector<int64_t> rows;
    rows.reserve(static_cast<size_t>(bag * n) + 1);
    if (goss_top > 0) {
      std::vector<double> a(n);
      for (int64_t i = 0; i < n; ++i) a[i] = std::abs(g[i]);
      const int64_t k_top = std::max<int64_t>(1, static_cast<int64_t>(goss_top * n));
      std::vector<double> tmp_a(a);
      std::nth_element(tmp_a.begin(), tmp_a.begin() + (n - k_top), tmp_a.end());
      const double thr = tmp_a[n - k_top];
      const double keep = goss_other / std::max(1e-12, 1.0 - goss_top);  // share of the rest kept
      const double w = (1.0 - goss_top) / std::max(1e-12, goss_other);   // their weight
      std::uniform_real_distribution<double> u(0.0, 1.0);
      for (int64_t i = 0; i < n; ++i) {
        if (a[i] >= thr) {
          rows.push_back(i);
        } else if (u(rng) < keep) {
          rows.push_back(i);
          g[i] *= w;
          h[i] *= w;
          gh[2 * i] = g[i];
          gh[2 * i + 1] = h[i];
        }
      }
    } else {
      int64_t need = static_cast<int64_t>(std::llround(bag * n));
      std::uniform_real_distribution<double> u(0.0, 1.0);
      for (int64_t i = 0; i < n && need > 0; ++i) {
        if (u(rng) * (n - i) < need) {
          rows.push_back(i);
          --need;
        }
      }
    }
    const int64_t mr = static_cast<int64_t>(rows.size());
    std::fill(in_bag.begin(), in_bag.end(), 0);
    for (int64_t r : rows) in_bag[r] = 1;
    if (it % refresh == 0 && n_layouts > 0) {
      if (layouts.empty()) {  // draw every layout's columns once (built when first used)
        layouts.resize(n_layouts);
        layout_cols.resize(n_layouts);
        layout_bytes.assign(n_layouts, 0);
        layout_last.assign(n_layouts, -1);
        std::vector<size_t> base(slots.size(), 0);
        for (int k = 0; k < n_layouts; ++k) {
          if (k % 7 == 0)
            for (size_t si = 0; si < slots.size(); ++si) {
              std::uniform_int_distribution<size_t> pick(0, slots[si].size() - 1);
              base[si] = pick(rng);
            }
          std::vector<int>& cols = layout_cols[k];
          cols = always;
          for (size_t si = 0; si < slots.size(); ++si)
            cols.push_back(slots[si][(base[si] + k % 7) % slots[si].size()]);
          std::sort(cols.begin(), cols.end());
          cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        }
      }
      std::uniform_int_distribution<int> pick_layout(0, n_layouts - 1);
      const int j = pick_layout(rng);
      if (cur_layout >= 0) swap_with(layouts[cur_layout]);  // return the current one to its slot
      if (layout_bytes[j] == 0) {
        // Free the least recently used layouts until one more (sized as the largest built so far)
        // fits the budget; the drawn one is always built.
        if (layout_budget > 0) {
          const int64_t need = *std::max_element(layout_bytes.begin(), layout_bytes.end());
          while (built_bytes > 0 && static_cast<double>(built_bytes + need) > layout_budget) {
            int lru = -1;
            for (int k = 0; k < n_layouts; ++k)
              if (layout_bytes[k] > 0 && (lru < 0 || layout_last[k] < layout_last[lru])) lru = k;
            layouts[lru] = Layout();  // frees its buffers
            built_bytes -= layout_bytes[lru];
            layout_bytes[lru] = 0;
          }
        }
        swap_with(layouts[j]);  // the (empty) slot's buffers become current; refill them
        used = layout_cols[j];
        loc.assign(m_cols, -1);
        build_current();
        layout_bytes[j] = std::max<int64_t>(1, current_bytes());
        built_bytes += layout_bytes[j];
        ++n_builds;
      } else {
        swap_with(layouts[j]);
      }
      layout_last[j] = it;
      cur_layout = j;
    } else if (it % refresh == 0) {
      // Feature sampling: always-used + slot_k per slot; local ids follow global order.
      used = always;
      for (const auto& sl : slots) {
        if (static_cast<int>(sl.size()) <= slot_k) {
          used.insert(used.end(), sl.begin(), sl.end());
        } else {
          for (int k = 0; k < slot_k; ++k) {
            std::uniform_int_distribution<size_t> pick(0, sl.size() - 1);
            used.push_back(sl[pick(rng)]);  // with replacement for k > 1 (dups removed below)
          }
        }
      }
      std::sort(used.begin(), used.end());
      used.erase(std::unique(used.begin(), used.end()), used.end());
      build_current();
    }
    const std::vector<double>& gs = g;
    const std::vector<double>& hs = h;
    t_subset += secs(ts);

    // Grow one tree, leaf-wise.
    ts = Clock::now();
    struct Leaf {
      int64_t begin, end;
      double G, H;
      int64_t C;
      HBVec<HB> hist;
      Split best;
      int parent_node;  // node index whose child pointer leads here (-1 for root)
      bool is_left;
      std::vector<int>
          active;  // local features with >= min_child non-zero rows here (only ones that can split)
    };
    std::vector<Leaf> leaves;
    std::vector<int64_t> order(rows);
    auto get_hist =
        [&]() {  // buffers are reused across splits and trees (contents are always overwritten)
          HBVec<HB> v;
          if (!pool.empty()) {
            v = std::move(pool.back());
            pool.pop_back();
          }
          v.resize(total_bins);
          return v;
        };
    // Best split of one feature (local l) given node totals; returns the feature's non-zero row
    // count in the node. One side of any split holds only non-zero rows, so fewer than min_child of
    // them means no valid split here or in any descendant (exact pruning).
    auto best_of_feature = [&](const HB* hist, int l, double G, double H, int64_t C,
                               Split* best) -> int64_t {
      const Feat& f = feats[used[l]];
      const HB* hb = hist + off[l];
      double sg = 0, sh = 0;
      int64_t sc = 0;
      for (int b = 0; b < f.nbin; ++b)
        if (b != f.zero_bin) {
          sg += hb[b].g;
          sh += hb[b].h;
          sc += hb[b].c;
        }
      if (sc < min_child) return sc;
      const double parent_gain = G * G / (H + lambda);
      double gl = 0, hl = 0;
      int64_t cl = 0;
      for (int b = 0; b + 1 < f.nbin; ++b) {
        if (b == f.zero_bin) {
          gl += G - sg;
          hl += H - sh;
          cl += C - sc;
        } else {
          gl += hb[b].g;
          hl += hb[b].h;
          cl += hb[b].c;
        }
        const int64_t cr = C - cl;
        const double hr = H - hl;
        if (cl < min_child || cr < min_child || hl < min_hess || hr < min_hess) continue;
        const double gr = G - gl;
        const double gain = gl * gl / (hl + lambda) + gr * gr / (hr + lambda) - parent_gain;
        if (gain > best->gain) *best = Split{gain, l, b, gl, hl, cl};
      }
      return sc;
    };
    // Root.
    auto tr0 = Clock::now();
    {
      Leaf root;
      root.begin = 0;
      root.end = mr;
      root.G = 0;
      root.H = 0;
      for (int64_t i : order) {
        root.G += gs[i];
        root.H += hs[i];
      }
      root.C = mr;
      root.hist = get_hist();
      root.parent_node = -1;
      root.is_left = false;
      // Root histogram by row streaming: chunk c's thread walks the bagged rows in ascending order
      // and reads each row's slice of chunk c (slices(c)), so reads are sequential and per-bin sums
      // keep the row order.
      std::vector<Split> cb(NC);
      std::vector<std::vector<int>> cact(NC);
      const int64_t* ord0 = order.data();
#pragma omp parallel for schedule(dynamic, 1)
      for (int c = 0; c < NC; ++c) {
        if (cf[c + 1] <= cf[c]) continue;
        const int64_t blo = off[cf[c]], bhi = off[cf[c + 1]];
        HB* hist = root.hist.data();
        HB* hc = hist + blo;  // the chunk's slice (sv ids are local to it)
        std::memset(static_cast<void*>(hist + blo), 0, sizeof(HB) * (bhi - blo));
        const RowSlices rsl = slices(c);  // rows' slices of chunk c
        for (int64_t k = 0; k < mr; ++k) {
          if (k + 16 < mr) rsl.prefetch(ord0[k + 16]);
          if (k + 8 < mr) MEDSBOOST_PREFETCH(sv.data() + rsl.beg(ord0[k + 8]));
          const int64_t i = ord0[k];
          const uint16_t* p = sv.data() + rsl.beg(i);
          const uint16_t* e = sv.data() + rsl.end(i);
          const double gi = gh[2 * i], hi = gh[2 * i + 1];
          for (; p < e; ++p) {
            hc[*p].g += gi;
            hc[*p].h += hi;
            hc[*p].c += 1;
          }
        }
        for (int l = cf[c]; l < cf[c + 1]; ++l)
          if (best_of_feature(hist, l, root.G, root.H, root.C, &cb[c]) >= min_child)
            cact[c].push_back(l);
      }
      for (int c = 0; c < NC; ++c) {
        if (cb[c].gain > root.best.gain) root.best = cb[c];
        root.active.insert(root.active.end(), cact[c].begin(), cact[c].end());
      }
      leaves.push_back(std::move(root));
    }
    t_root += secs(tr0);
    Tree tree;
    std::vector<int64_t> tmp(mr);
    while (static_cast<int>(leaves.size()) < num_leaves) {
      int pick = -1;
      double bg = 1e-12;
      for (int i = 0; i < static_cast<int>(leaves.size()); ++i)
        if (leaves[i].best.gain > bg) {
          bg = leaves[i].best.gain;
          pick = i;
        }
      if (pick < 0) break;
      Leaf& P = leaves[pick];
      const Split s = P.best;
      const int l = s.feat;
      const Feat& f = feats[used[l]];
      auto tp0 = Clock::now();
      // Partition P's rows (stable): left = bin <= thr.
      int64_t nl = 0, nr = 0;
      const int gf = used[l];
      const int64_t col_nnz = csc_ptr[gf + 1] - csc_ptr[gf];
      const int64_t np = P.end - P.begin;
      if (static_cast<int64_t>(dir.size()) < np) dir.resize(np);
      // Parallel regions only where a serial loop would take long: a few nanoseconds per row for
      // the lookups and column flags, far more for the per-row search.
      const bool par = np >= (int64_t{1} << 18);
      const bool col_par = col_nnz >= (int64_t{1} << 18);
      const bool par_search = np >= 16384;
      const bool by_column = np * 8 > col_nnz;
      const int lc = static_cast<int>(std::upper_bound(cf.begin(), cf.end(), l) - cf.begin()) -
                     1;  // l's chunk
      const uint16_t flo = static_cast<uint16_t>(off[l] - off[cf[lc]]),
                     fhi = static_cast<uint16_t>(off[l + 1] - off[cf[lc]]);  // chunk-local
      const bool reused = split_before[gf] != 0;
      split_before[gf] = 1;
      if (dense_of[gf] < 0 && reused && static_cast<int64_t>(dense.size()) < max_dense) {
        dense_of[gf] = static_cast<int32_t>(dense.size());
        dense.emplace_back(n, uint8_t{255});
        uint8_t* d = dense.back().data();
        st.each_par(csc_ptr[gf], csc_ptr[gf + 1], col_par,
                    [&](int64_t j, int64_t r) { d[r] = col_bins[j]; });
      }
      const bool dense_inline = dense_of[gf] >= 0 && np < 65536;
      if (dense_inline) {              // small node: decide and place in one serial pass (below)
      } else if (dense_of[gf] >= 0) {  // one lookup per row
        const uint8_t* d = dense[dense_of[gf]].data();
        const bool zero_left = f.zero_bin <= s.thr;
        const int thr = s.thr;
#pragma omp parallel for schedule(static) if (par)
        for (int64_t k = 0; k < np; ++k) {
          const uint8_t v = d[order[P.begin + k]];
          dir[k] = (v == 255 ? zero_left : v <= thr) ? 1 : 0;
        }
      } else if (by_column) {  // flag rows from the column, then a sequential lookup per row
        st.each_par(csc_ptr[gf], csc_ptr[gf + 1], col_par, [&](int64_t j, int64_t r) {
          if (col_bins[j] != 255) flag[r] = col_bins[j] <= s.thr ? 1 : 2;
        });
        const bool zero_left = f.zero_bin <= s.thr;
#pragma omp parallel for schedule(static) if (par)
        for (int64_t k = 0; k < np; ++k) {
          const uint8_t fl = flag[order[P.begin + k]];
          dir[k] = (fl == 0 ? zero_left : fl == 1) ? 1 : 0;
        }
        st.each_par(csc_ptr[gf], csc_ptr[gf + 1], col_par,
                    [&](int64_t, int64_t r) { flag[r] = 0; });
      } else {
        const RowSlices rsl = slices(lc);
#pragma omp parallel for schedule(static) if (par_search)
        for (int64_t k = 0; k < np; ++k) {
          if (k + 16 < np) rsl.prefetch(order[P.begin + k + 16]);
          if (k + 8 < np) MEDSBOOST_PREFETCH(sv.data() + rsl.beg(order[P.begin + k + 8]));
          const int64_t i = order[P.begin + k];
          // Search only the row's slice of the feature's chunk.
          const uint16_t* a = sv.data() + rsl.beg(i);
          const uint16_t* b = sv.data() + rsl.end(i);
          const uint16_t* q = std::lower_bound(a, b, flo);
          const int bin = (q != b && *q < fhi) ? static_cast<int>(*q - flo) : f.zero_bin;
          dir[k] = bin <= s.thr ? 1 : 0;
        }
      }
      if (dense_inline) {
        const uint8_t* d = dense[dense_of[gf]].data();
        const bool zero_left = f.zero_bin <= s.thr;
        const int thr = s.thr;
        for (int64_t k = 0; k < np; ++k) {  // stable placement: left rows in place, right via tmp
          const int64_t i = order[P.begin + k];
          const uint8_t v = d[i];
          if (v == 255 ? zero_left : v <= thr) {
            order[P.begin + nl++] = i;
          } else {
            tmp[nr++] = i;
          }
        }
      } else {
        for (int64_t k = 0; k < np;
             ++k) {  // stable placement: left rows in place, right rows via tmp
          const int64_t i = order[P.begin + k];
          if (dir[k]) {
            order[P.begin + nl++] = i;
          } else {
            tmp[nr++] = i;
          }
        }
      }
      std::copy(tmp.begin(), tmp.begin() + nr, order.begin() + P.begin + nl);
      // Record the split in the tree.
      const int node_id = static_cast<int>(tree.nodes.size());
      tree.nodes.push_back(Node{used[l], s.thr, 0, 0, s.gain, P.H, P.C});
      if (P.parent_node >= 0) {
        if (P.is_left)
          tree.nodes[P.parent_node].left = node_id;
        else
          tree.nodes[P.parent_node].right = node_id;
      }
      Leaf Lc, Rc;
      Lc.begin = P.begin;
      Lc.end = P.begin + nl;
      Lc.G = s.gl;
      Lc.H = s.hl;
      Lc.C = s.cl;
      Rc.begin = P.begin + nl;
      Rc.end = P.end;
      Rc.G = P.G - s.gl;
      Rc.H = P.H - s.hl;
      Rc.C = P.C - s.cl;
      Lc.parent_node = Rc.parent_node = node_id;
      Lc.is_left = true;
      Rc.is_left = false;
      const bool left_small = (Lc.end - Lc.begin) <= (Rc.end - Rc.begin);
      Leaf& S = left_small ? Lc : Rc;
      Leaf& B = left_small ? Rc : Lc;
      S.hist = get_hist();
      B.hist = std::move(P.hist);
      const std::vector<int> act = std::move(P.active);
      t_part += secs(tp0);
      auto tsr = Clock::now();
      const int64_t* ord = order.data();
      const bool parallel =
          act.size() >= 256;  // enough per-feature work to repay one synchronisation
      std::vector<Split> cs(NC), cbig(NC);
      std::vector<std::vector<int>> as(NC), ab(NC);
      // act is ascending: each chunk's active features are a contiguous sub-range of it.
      std::vector<int> qa(NC + 1);
      for (int c = 0; c <= NC; ++c)
        qa[c] = static_cast<int>(std::lower_bound(act.begin(), act.end(), cf[c]) - act.begin());
#pragma omp parallel for schedule(dynamic, 1) if (parallel)
      for (int c = 0; c < NC; ++c) {
        if (qa[c + 1] <= qa[c]) continue;  // no active feature here: rows are not touched
        HB* hs_ = S.hist.data();
        HB* hb_ = B.hist.data();
        HB* hsc = hs_ + off[cf[c]];  // the chunk's slice (sv ids are local to it)
        for (int q = qa[c]; q < qa[c + 1]; ++q) {
          const int ll = act[q];
          std::memset(static_cast<void*>(hs_ + off[ll]), 0, sizeof(HB) * (off[ll + 1] - off[ll]));
        }
        // Entries of inactive features of this chunk land in never-read slots of the buffer:
        // harmless.
        const RowSlices rsl = slices(c);  // rows' slices of chunk c
        for (int64_t k = S.begin; k < S.end; ++k) {
          if (k + 16 < S.end) rsl.prefetch(ord[k + 16]);
          if (k + 8 < S.end) {
            const int64_t i8 = ord[k + 8];
            const uint16_t* p8 = sv.data() + rsl.beg(i8);
            MEDSBOOST_PREFETCH(p8);
            MEDSBOOST_PREFETCH(p8 + 32);
            MEDSBOOST_PREFETCH(gh.data() + 2 * i8);
          }
          const int64_t i = ord[k];
          const uint16_t* p = sv.data() + rsl.beg(i);
          const uint16_t* b = sv.data() + rsl.end(i);
          const double gi = gh[2 * i], hi = gh[2 * i + 1];
          for (; p < b; ++p) {
            hsc[*p].g += gi;
            hsc[*p].h += hi;
            hsc[*p].c += 1;
          }
        }
        for (int q = qa[c]; q < qa[c + 1]; ++q) {
          const int ll = act[q];
          for (int64_t z = off[ll]; z < off[ll + 1]; ++z) {
            hb_[z].g -= hs_[z].g;
            hb_[z].h -= hs_[z].h;
            hb_[z].c -= hs_[z].c;
          }
          if (best_of_feature(hs_, ll, S.G, S.H, S.C, &cs[c]) >= min_child) as[c].push_back(ll);
          if (best_of_feature(hb_, ll, B.G, B.H, B.C, &cbig[c]) >= min_child) ab[c].push_back(ll);
        }
      }
      for (int c = 0; c < NC; ++c) {
        if (cs[c].gain > S.best.gain) S.best = cs[c];
        if (cbig[c].gain > B.best.gain) B.best = cbig[c];
        S.active.insert(S.active.end(), as[c].begin(), as[c].end());
        B.active.insert(B.active.end(), ab[c].begin(), ab[c].end());
      }
      if (parallel) {
        t_big += secs(tsr);
        ++n_big;
      } else {
        t_small += secs(tsr);
        ++n_small;
      }
      leaves[pick] = std::move(Lc);
      leaves.push_back(std::move(Rc));
    }
    // Leaf values, leaf pointers.
    const int n_leaves = static_cast<int>(leaves.size());
    tree.leaf_value.resize(n_leaves);
    tree.leaf_hess.resize(n_leaves);
    tree.leaf_count.resize(n_leaves);
    for (int i = 0; i < n_leaves; ++i) {
      Leaf& Lf = leaves[i];
      tree.leaf_value[i] = -lr * Lf.G / (Lf.H + lambda);
      tree.leaf_hess[i] = Lf.H;
      tree.leaf_count[i] = Lf.C;
      if (Lf.parent_node >= 0) {
        if (Lf.is_left)
          tree.nodes[Lf.parent_node].left = ~i;
        else
          tree.nodes[Lf.parent_node].right = ~i;
      }
    }
    if (tree.nodes.empty()) {  // no valid split: single-leaf tree
      tree.nodes.push_back(Node{0, 0, ~0, ~0, 0.0, leaves[0].H, leaves[0].C});
      tree.leaf_value.assign(1, -lr * leaves[0].G / (leaves[0].H + lambda));
      tree.leaf_hess.assign(1, leaves[0].H);
      tree.leaf_count.assign(1, leaves[0].C);
    }
    for (auto& Lf : leaves)
      if (!Lf.hist.empty()) pool.push_back(std::move(Lf.hist));
    t_grow += secs(ts);

    // Scores: all train rows (bagged and not), tuning, held-out.
    ts = Clock::now();
    for (int li = 0; li < static_cast<int>(leaves.size()); ++li)
      for (int64_t k = leaves[li].begin; k < leaves[li].end; ++k)
        score[order[k]] += tree.leaf_value[li];
    if (tree.leaf_value.size() == 1) {
#pragma omp parallel for schedule(static)
      for (int64_t i = 0; i < n; ++i)
        if (!in_bag[i]) score[i] += tree.leaf_value[0];
      for (int64_t i = 0; i < n_tun; ++i) s_tun[i] += tree.leaf_value[0];
      for (int64_t i = 0; i < n_held; ++i) s_held[i] += tree.leaf_value[0];
    } else {
      const size_t nn = tree.nodes.size();
      std::vector<const uint8_t*> d_tr(nn), d_tu(nn), d_ho(nn);
      for (size_t k = 0; k < nn; ++k) {
        const int gfk = tree.nodes[k].feat;
        d_tr[k] = dense_of[gfk] >= 0 ? dense[dense_of[gfk]].data() : nullptr;
        d_tu[k] = tu.dense_bins(gfk);
        d_ho[k] = ho.dense_bins(gfk);
      }
#pragma omp parallel for schedule(static)
      for (int64_t i = 0; i < n_tun; ++i)
        s_tun[i] += tree.leaf_value[route_cols(tree, tu, d_tu, i, feats)];
#pragma omp parallel for schedule(static)
      for (int64_t i = 0; i < n_held; ++i)
        s_held[i] += tree.leaf_value[route_cols(tree, ho, d_ho, i, feats)];
#pragma omp parallel for schedule(static)
      for (int64_t i = 0; i < n; ++i) {
        if (in_bag[i]) continue;
        int node = 0;
        while (node >= 0) {
          const Node& tn = tree.nodes[node];
          if (d_tr[node] != nullptr) {
            const uint8_t v = d_tr[node][i];
            node = (v == 255 ? feats[tn.feat].zero_bin : v) <= tn.thr ? tn.left : tn.right;
            continue;
          }
          const int l = loc[tn.feat];
          const int lc =
              static_cast<int>(std::upper_bound(cf.begin(), cf.end(), l) - cf.begin()) - 1;
          const uint16_t flo = static_cast<uint16_t>(off[l] - off[cf[lc]]),
                         fhi = static_cast<uint16_t>(off[l + 1] - off[cf[lc]]);
          const RowSlices rsl = slices(lc);
          const uint16_t* a = sv.data() + rsl.beg(i);
          const uint16_t* b = sv.data() + rsl.end(i);
          const uint16_t* q = std::lower_bound(a, b, flo);
          const int bin =
              (q != b && *q < fhi) ? static_cast<int>(*q - flo) : feats[tn.feat].zero_bin;
          node = bin <= tn.thr ? tn.left : tn.right;
        }
        score[i] += tree.leaf_value[~node];
      }
    }

    t_score += secs(ts);
    ++trees;
    all_trees.push_back(std::move(tree));
    const double loss = logloss(s_tun, y_tun);
    if (loss < best_loss) {
      best_loss = loss;
      best_iter = it + 1;
      best_tun = s_tun;
      best_held = s_held;
    } else if (it + 1 - best_iter >= patience) {
      break;
    }
  }
  std::copy(best_tun.begin(), best_tun.end(), out_tun);
  std::copy(best_held.begin(), best_held.end(), out_held);
  info[0] = best_iter;
  info[1] = trees;
  info[4] = secs(t_trees);
  info[5] = t_subset;
  info[6] = t_grow;
  info[7] = t_score;
  info[9] = t_root;
  info[10] = t_part;
  info[11] = t_big;
  info[12] = t_small;
  info[13] = n_big;
  info[14] = n_small;
  info[15] = static_cast<double>(n_builds);
  Model* model = new Model();
  model->m_cols = m_cols;
  model->init = init;
  all_trees.resize(best_iter);
  model->trees = std::move(all_trees);
  std::vector<char> seen(m_cols, 0);
  for (const Tree& t : model->trees)
    if (t.leaf_value.size() > 1)
      for (const Node& tn : t.nodes) seen[tn.feat] = 1;
  for (int64_t c = 0; c < m_cols; ++c)
    if (seen[c]) {
      model->fids.push_back(static_cast<int>(c));
      model->fs.push_back(feats[c]);
    }
  model->index();
  return model;
}

static void* train_impl(TrainData& D, const float* y, const float* y_tun, const int32_t* slot_of,
                        const double* params, double* out_tun, double* out_held, double* info) {
  if (params[17] != 0) return train_t<HB64>(D, y, y_tun, slot_of, params, out_tun, out_held, info);
  return train_t<HB32>(D, y, y_tun, slot_of, params, out_tun, out_held, info);
}

extern "C" {

// Streaming binned input: the float matrix never exists whole. medsboost_binner_new, then
// medsboost_binner_add for each row shard (CSC with m_cols columns, int64 column pointers, int32
// rows local to the shard, float values), in row order, then medsboost_binner_finish. A column's
// bins come from its first sample_k non-zero values (all of them when it has fewer). Evaluation
// (tuning) rows go through medsboost_binner_new_frozen(<finished training binner>), which reuses
// its bins. Errors: -1 or null, message in medsboost_last_error.
void* medsboost_binner_new(int64_t m_cols, int max_bin, int64_t sample_k, int threads) {
  return c_call<void*>(nullptr, [&] { return new Binner(m_cols, max_bin, sample_k, threads); });
}

void* medsboost_binner_new_frozen(const void* train, int threads) {
  return c_call<void*>(nullptr, [&] {
    const Binner& t = *static_cast<const Binner*>(train);
    if (!t.done || t.frozen)
      throw std::invalid_argument("medsboost_binner_new_frozen needs a finished training binner");
    return new Binner(t, threads);
  });
}

int medsboost_binner_add(void* b, int64_t rows, const int64_t* ptr, const int32_t* idx,
                         const float* val) {
  return c_call(-1, [&] {
    static_cast<Binner*>(b)->add(rows, ptr, idx, val);
    return 0;
  });
}

int medsboost_binner_finish(void* b) {
  return c_call(-1, [&] {
    static_cast<Binner*>(b)->finish();
    return 0;
  });
}

// out: [0] rows, [1] stored entries, [2] store bytes, [3] add seconds, [4] finish seconds, [5]
// input non-zeros, [6] columns whose bins came from a sample (more than sample_k values)
int medsboost_binner_stats(const void* b, double* out) {
  const Binner& t = *static_cast<const Binner*>(b);
  out[0] = static_cast<double>(t.n);
  out[1] = t.st.ptr.empty() ? 0.0 : static_cast<double>(t.st.ptr[t.m]);
  out[2] = static_cast<double>(t.st.memory_bytes());
  out[3] = t.t_add;
  out[4] = t.t_finish;
  out[5] = static_cast<double>(t.nnz_in);
  int64_t sampled = 0;
  if (!t.frozen && t.done)
    for (int64_t c = 0; c < t.m; ++c) sampled += t.st.ptr[c + 1] - t.st.ptr[c] > t.sample_k;
  out[6] = static_cast<double>(sampled);
  return 0;
}

// Makes the columns of a finished training binner with fewer than min_nnz stored entries unusable
// (never split on; their entries stay stored). Returns the number of columns still usable.
int64_t medsboost_binner_drop_rare(void* b, int64_t min_nnz) {
  Binner& t = *static_cast<Binner*>(b);
  if (!t.done || t.frozen) return -1;
  int64_t usable = 0;
  for (int64_t c = 0; c < t.m; ++c) {
    if (t.st.ptr[c + 1] - t.st.ptr[c] < min_nnz) set_unusable(&t.feats[c]);
    usable += t.feats[c].nbin >= 2;
  }
  return usable;
}

// Makes the columns with keep[c] == 0 unusable, as drop_rare does.
int64_t medsboost_binner_keep(void* b, const uint8_t* keep) {
  Binner& t = *static_cast<Binner*>(b);
  if (!t.done || t.frozen) return -1;
  int64_t usable = 0;
  for (int64_t c = 0; c < t.m; ++c) {
    if (!keep[c]) set_unusable(&t.feats[c]);
    usable += t.feats[c].nbin >= 2;
  }
  return usable;
}

void medsboost_binner_free(void* b) { delete static_cast<Binner*>(b); }

// A finished binner as arrays, so the caller can store it and rebuild it later (a hyperparameter
// sweep then bins its data once): medsboost_binner_view gives the sizes and the store's own arrays
// (no copy, valid until the binner changes or is freed), medsboost_binner_feats copies the bins,
// and medsboost_binner_import rebuilds a finished binner from them. sizes: [0] m, [1] n, [2] input
// nnz, [3] sample_k, [4] max_bin, [5] frozen, [6] entries,
//        [7] row bytes, [8] skip entries, [9] bin bounds (all columns)
// arrays: [0] ptr (m + 1 int64), [1] bin (entries uint8), [2] row bytes (uint8),
//         [3] bpos (skip entries int64), [4] brow (skip entries uint32)
int medsboost_binner_view(const void* b, int64_t* sizes, const void** arrays) {
  return c_call<int>(-1, [&] {
    const Binner& B = *static_cast<const Binner*>(b);
    if (!B.done || B.st.raw != nullptr)
      throw std::invalid_argument(
          "medsboost_binner_view needs a finished binner that holds its data");
    int64_t bounds = 0;
    for (const Feat& f : B.feats) bounds += static_cast<int64_t>(f.ub.size());
    const int64_t v[10] = {B.m,
                           B.n,
                           B.nnz_in,
                           B.sample_k,
                           B.max_bin,
                           B.frozen ? 1 : 0,
                           static_cast<int64_t>(B.st.bin.size()),
                           static_cast<int64_t>(B.st.bytes.size()),
                           static_cast<int64_t>(B.st.bpos.size()),
                           bounds};
    std::copy(v, v + 10, sizes);
    arrays[0] = B.st.ptr.data();
    arrays[1] = B.st.bin.data();
    arrays[2] = B.st.bytes.data();
    arrays[3] = B.st.bpos.data();
    arrays[4] = B.st.brow.data();
    return 0;
  });
}

// Bin bounds over all columns (the size of medsboost_binner_feats's ub).
int64_t medsboost_binner_bounds(const void* b) {
  int64_t bounds = 0;
  for (const Feat& f : static_cast<const Binner*>(b)->feats)
    bounds += static_cast<int64_t>(f.ub.size());
  return bounds;
}

// The bins of every column: nbin and zero_bin (m int32 each), ub_off (m + 1 int64), ub (bounds).
int medsboost_binner_feats(const void* b, int32_t* nbin, int32_t* zero_bin, int64_t* ub_off,
                           float* ub) {
  return c_call<int>(-1, [&] {
    const Binner& B = *static_cast<const Binner*>(b);
    ub_off[0] = 0;
    for (int64_t c = 0; c < B.m; ++c) {
      const Feat& f = B.feats[c];
      nbin[c] = f.nbin;
      zero_bin[c] = f.zero_bin;
      std::copy(f.ub.begin(), f.ub.end(), ub + ub_off[c]);
      ub_off[c + 1] = ub_off[c] + static_cast<int64_t>(f.ub.size());
    }
    return 0;
  });
}

void* medsboost_binner_import(const int64_t* sizes, const int64_t* ptr, const uint8_t* bin,
                              const uint8_t* bytes, const int64_t* bpos, const uint32_t* brow,
                              const int32_t* nbin, const int32_t* zero_bin, const int64_t* ub_off,
                              const float* ub, int threads) {
  return c_call<void*>(nullptr, [&] {
    const int64_t m = sizes[0], n = sizes[1], E = sizes[6], nbytes = sizes[7], nskip = sizes[8];
    auto bad = [](const char* what) {
      throw std::invalid_argument(std::string("medsboost_binner_import: ") + what);
    };
    if (m < 0 || n < 0 || n > std::numeric_limits<int32_t>::max() || E < 0 || nbytes < 0)
      bad("bad sizes");
    if (sizes[4] < 1 || sizes[4] > 255) bad("bad max_bin");
    if (nskip != (E + kSkip - 1) / kSkip + 1) bad("skip index size does not match the entries");
    if (ptr[0] != 0 || ptr[m] != E) bad("column pointers do not match the entries");
    for (int64_t c = 0; c < m; ++c)
      if (ptr[c + 1] < ptr[c]) bad("column pointers are not ascending");
    for (int64_t k = 0; k < nskip; ++k)
      if (bpos[k] < 0 || bpos[k] > nbytes || brow[k] >= std::max<int64_t>(n, 1))
        bad("bad skip index");
    if (ub_off[0] != 0 || ub_off[m] != sizes[9]) bad("bin bounds do not match their offsets");
    auto* B = new Binner(m, static_cast<int>(sizes[4]), sizes[3], threads);
    std::unique_ptr<Binner> own(B);
    B->n = n;
    B->nnz_in = sizes[2];
    B->frozen = sizes[5] != 0;
    std::vector<std::vector<uint32_t>>().swap(B->buf_row);
    std::vector<std::vector<float>>().swap(B->buf_val);
    for (int64_t c = 0; c < m; ++c) {
      Feat& f = B->feats[c];
      const int64_t a = ub_off[c], e = ub_off[c + 1];
      if (e < a || nbin[c] != e - a || nbin[c] > 255 ||
          (nbin[c] > 0 && (zero_bin[c] < 0 || zero_bin[c] >= nbin[c])))
        bad("bad bins");
      f.nbin = nbin[c];
      f.zero_bin = zero_bin[c];
      f.ub.assign(ub + a, ub + e);
      B->settled[c] = 1;
    }
    // Every entry: a bin of its column (or 255, the zero bin), a row in [0, n) above the column's
    // previous one, with the skip index at every kSkip-th entry: a damaged file cannot make
    // training read or write out of bounds.
    int bad_col = 0;
#pragma omp parallel for schedule(dynamic, 256) reduction(| : bad_col)
    for (int64_t c = 0; c < m; ++c) {
      const int64_t a = ptr[c], e = ptr[c + 1];
      if (a == e) continue;
      const uint8_t* end = bytes + nbytes;
      const uint8_t* q = bytes + bpos[a / kSkip];
      for (int64_t k = a - a % kSkip; k < a && q < end; ++k)
        while (q < end && (*q++ & 128)) {
        }
      int64_t r = -1;
      for (int64_t j = a; j < e; ++j) {
        if (bin[j] != 255 && bin[j] >= nbin[c]) {
          bad_col = 1;
          break;
        }
        if (j % kSkip == 0 && bytes + bpos[j / kSkip] != q) {
          bad_col = 1;
          break;
        }
        uint32_t v = 0;
        int shift = 0;
        bool more = true;
        while (more) {
          if (q >= end || shift > 28) {
            more = false;
            v = std::numeric_limits<uint32_t>::max();
            break;
          }
          v |= static_cast<uint32_t>(*q & 127) << shift;
          more = (*q++ & 128) != 0;
          shift += 7;
        }
        const int64_t row = j == a ? static_cast<int64_t>(v) : r + v;
        if (v == std::numeric_limits<uint32_t>::max() || row >= n || (j > a && v == 0) ||
            (j % kSkip == 0 && brow[j / kSkip] != row)) {
          bad_col = 1;
          break;
        }
        r = row;
      }
    }
    if (bad_col) bad("damaged entries (bins, rows or skip index)");
    ColStore& st = B->st;
    st.n = n;
    st.m = m;
    st.ptr.assign(ptr, ptr + m + 1);
    st.bin.assign(bin, bin + E);
    st.bytes.assign(bytes, bytes + nbytes);
    st.bpos.assign(bpos, bpos + nskip);
    st.brow.assign(brow, brow + nskip);
    B->done = true;
    return static_cast<void*>(own.release());
  });
}

// Raw scores (log-odds) of the rows of a finished frozen binner holding the model's training bins,
// without the float values: the trees split on bins. Same scores as medsboost_predict on those
// rows.
int medsboost_predict_binned(const void* model, const void* binner, int threads, double* out) {
  return c_call<int>(-1, [&] {
    const Model& M = *static_cast<const Model*>(model);
    const Binner& B = *static_cast<const Binner*>(binner);
    if (!B.done || !B.frozen || B.st.raw != nullptr)
      throw std::invalid_argument("medsboost_predict_binned needs a finished frozen binner");
    if (B.m != M.m_cols)
      throw std::invalid_argument("the binner and the model have different columns");
    for (size_t i = 0; i < M.fids.size(); ++i) {
      const Feat& a = M.fs[i];
      const Feat& b = B.feats[M.fids[i]];
      if (a.nbin != b.nbin || a.zero_bin != b.zero_bin || a.ub != b.ub)
        throw std::invalid_argument("the binner's bins are not the model's training bins");
    }
    omp_set_num_threads(std::max(1, threads));
    ColBins cb = B.to_colbins();
    const int64_t n = cb.n;
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) out[i] = M.init;
    for (const Tree& t : M.trees) {
      if (t.leaf_value.size() == 1) {
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; ++i) out[i] += t.leaf_value[0];
        continue;
      }
      std::vector<const uint8_t*> d(t.nodes.size());
      for (size_t k = 0; k < t.nodes.size(); ++k) d[k] = cb.dense_bins(t.nodes[k].feat);
#pragma omp parallel for schedule(static)
      for (int64_t i = 0; i < n; ++i) out[i] += t.leaf_value[route_cols(t, cb, d, i, B.feats)];
    }
    return 0;
  });
}

// Trains from finished binners (train, and a frozen one for the tuning rows). Takes over their
// data: both binners are left empty (free them afterwards). params / outputs as medsboost_train,
// without held-out rows.
void* medsboost_train_binned(void* train, const float* y, void* tuning, const float* y_tun,
                             const int32_t* slot_of, const double* params, double* out_tun,
                             double* info) {
  return c_call<void*>(nullptr, [&] {
    Binner& tr = *static_cast<Binner*>(train);
    Binner& tu = *static_cast<Binner*>(tuning);
    if (!tr.done || tr.frozen || !tu.done || !tu.frozen || tu.m != tr.m)
      throw std::invalid_argument(
          "medsboost_train_binned needs a finished training binner and a finished frozen binner");
    auto t0 = Clock::now();
    omp_set_num_threads(static_cast<int>(params[0]));
    TrainData D;
    D.n = tr.n;
    D.m = tr.m;
    D.feats = tr.feats;
    D.tu = tu.to_colbins();
    tu.st = ColStore();  // free the tuning store
    D.ho = no_rows(tr.m);
    D.st = std::exchange(tr.st, ColStore());
    int64_t kept = 0;
#pragma omp parallel for reduction(+ : kept)
    for (int64_t j = 0; j < static_cast<int64_t>(D.st.bin.size()); ++j) kept += D.st.bin[j] != 255;
    D.kept = kept;
    info[2] = tr.t_add + tr.t_finish;
    info[3] = tu.t_add + tu.t_finish + secs(t0);
    double no_held = 0;
    return train_impl(D, y, y_tun, slot_of, params, out_tun, &no_held, info);
  });
}

// Trains on some rows of a finished training binner, which stays usable (ensemble members share
// it): fit_rows (ascending) are trained on, stop_rows (ascending, disjoint from them) early-stopped
// on; y_fit / y_stop are their labels. params / outputs as medsboost_train, without held-out rows
// (out_stop: raw scores of the stop rows).
void* medsboost_train_rows(const void* train, const int64_t* fit_rows, int64_t n_fit,
                           const float* y_fit, const int64_t* stop_rows, int64_t n_stop,
                           const float* y_stop, const int32_t* slot_of, const double* params,
                           double* out_stop, double* info) {
  return c_call<void*>(nullptr, [&] {
    const Binner& tr = *static_cast<const Binner*>(train);
    if (!tr.done || tr.frozen)
      throw std::invalid_argument("medsboost_train_rows needs a finished training binner");
    auto t0 = Clock::now();
    omp_set_num_threads(static_cast<int>(params[0]));
    TrainData D = subset_rows(tr, fit_rows, n_fit, stop_rows, n_stop);
    info[2] = 0;
    info[3] = secs(t0);
    double no_held = 0;
    return train_impl(D, y_fit, y_stop, slot_of, params, out_stop, &no_held, info);
  });
}

// Benchmark entry point: train, write tuning / held-out raw scores, free the model.
int medsboost_fit(int64_t n, int64_t m_cols, const int64_t* csc_ptr, const int32_t* csc_idx,
                  const float* csc_val, const float* y, int64_t n_tun, const int64_t* tun_ptr,
                  const int32_t* tun_idx, const float* tun_val, const float* y_tun, int64_t n_held,
                  const int64_t* held_ptr, const int32_t* held_idx, const float* held_val,
                  const int32_t* slot_of, const double* params, double* out_tun, double* out_held,
                  double* info) {
  void* m = medsboost_train(n, m_cols, csc_ptr, csc_idx, csc_val, y, n_tun, tun_ptr, tun_idx,
                            tun_val, y_tun, n_held, held_ptr, held_idx, held_val, slot_of, params,
                            out_tun, out_held, info);
  delete static_cast<Model*>(m);
  return 0;
}

// Raw scores (log-odds) for a CSR matrix with sorted column indices and the training column layout.
int medsboost_predict(const void* model, int64_t n, const int64_t* ptr, const int32_t* idx,
                      const float* val, int threads, double* out) {
  const Model& m = *static_cast<const Model*>(model);
#pragma omp parallel for schedule(dynamic, 256) num_threads(threads)
  for (int64_t r = 0; r < n; ++r)
    out[r] = predict_row(m, idx + ptr[r], val + ptr[r], ptr[r + 1] - ptr[r]);
  return 0;
}

int64_t medsboost_num_trees(const void* model) {
  return static_cast<int64_t>(static_cast<const Model*>(model)->trees.size());
}

int64_t medsboost_num_features(const void* model) {
  return static_cast<const Model*>(model)->m_cols;
}

// Renumbers the model's columns: column c becomes new_of_old[c] (-1: dropped) of m_new columns.
int medsboost_remap_columns(void* model, int64_t m_new, const int32_t* new_of_old) {
  Model& m = *static_cast<Model*>(model);
  std::vector<int> fids(m.fids.size());
  for (size_t i = 0; i < fids.size(); ++i) {
    fids[i] = new_of_old[m.fids[i]];
    if (fids[i] < 0) return 1;
  }
  for (Tree& t : m.trees)
    for (Node& tn : t.nodes) tn.feat = new_of_old[tn.feat];
  m.fids = std::move(fids);
  m.m_cols = m_new;
  m.index();
  return 0;
}

void medsboost_free(void* model) { delete static_cast<Model*>(model); }

// Text format: header, init score, features (id, nbin, zero bin, upper bounds), trees (nodes, then
// leaf values). Version 1 nodes are "feature threshold left right". With save_stats the header says
// version 2, each node line ends with "gain hess count" (Node), and each tree's leaf values line is
// followed by a line of leaf hessian sums and a line of leaf row counts. Without save_stats the
// file is exactly what medsboost_save always wrote, so older readers still load it.
int medsboost_save_ex(const void* model, const char* path, int save_stats) {
  const Model& m = *static_cast<const Model*>(model);
  if (save_stats && !m.has_stats) return 2;  // loaded from a file without them: nothing to write
  std::ofstream out(path);
  if (!out) return 1;
  out.precision(17);
  out << "medsboost " << (save_stats ? 2 : 1) << "\n"
      << "num_columns " << m.m_cols << "\n"
      << "init " << m.init << "\n";
  out << "features " << m.fids.size() << "\n";
  for (size_t i = 0; i < m.fids.size(); ++i) {
    const Feat& f = m.fs[i];
    out << m.fids[i] << " " << f.nbin << " " << f.zero_bin;
    for (float u : f.ub) {
      if (std::isinf(u))
        out << " inf";
      else
        out << " " << static_cast<double>(u);
    }
    out << "\n";
  }
  out << "trees " << m.trees.size() << "\n";
  for (const Tree& t : m.trees) {
    out << "tree " << t.nodes.size() << " " << t.leaf_value.size() << "\n";
    for (const Node& tn : t.nodes) {
      out << tn.feat << " " << tn.thr << " " << tn.left << " " << tn.right;
      if (save_stats) out << " " << tn.gain << " " << tn.hess << " " << tn.count;
      out << "\n";
    }
    for (size_t i = 0; i < t.leaf_value.size(); ++i) out << (i ? " " : "") << t.leaf_value[i];
    out << "\n";
    if (save_stats) {
      for (size_t i = 0; i < t.leaf_hess.size(); ++i) out << (i ? " " : "") << t.leaf_hess[i];
      out << "\n";
      for (size_t i = 0; i < t.leaf_count.size(); ++i) out << (i ? " " : "") << t.leaf_count[i];
      out << "\n";
    }
  }
  return out.good() ? 0 : 1;
}

int medsboost_save(const void* model, const char* path) {
  return medsboost_save_ex(model, path, 0);
}

// Per-column importance into out[num_columns]: kind 0 = number of splits on the column, kind 1 =
// total split gain. Single-leaf trees have no splits. Returns 2 for gains of a model loaded without
// them.
int medsboost_feature_importance(const void* model, int kind, double* out) {
  const Model& m = *static_cast<const Model*>(model);
  if (kind != 0 && kind != 1) return 1;
  if (kind == 1 && !m.has_stats) return 2;
  std::fill(out, out + m.m_cols, 0.0);
  for (const Tree& t : m.trees) {
    if (t.leaf_value.size() == 1) continue;
    for (const Node& tn : t.nodes) out[tn.feat] += kind == 0 ? 1.0 : tn.gain;
  }
  return 0;
}

// The columns the trees split on (ascending), which medsboost_shap reports contributions for.
int64_t medsboost_num_used_features(const void* model) {
  return static_cast<int64_t>(static_cast<const Model*>(model)->fids.size());
}

int medsboost_used_features(const void* model, int32_t* out) {
  const Model& m = *static_cast<const Model*>(model);
  std::copy(m.fids.begin(), m.fids.end(), out);
  return 0;
}

// Exact path-dependent TreeSHAP contributions (log-odds) of a CSR matrix with sorted column
// indices: out[r * (k + 1) + i] for the k used features (medsboost_used_features order), then the
// expected value in the last slot, so each row of out sums to the row's raw score. Uses the node
// row counts saved with save_stats: returns 2 for a model loaded without them.
int medsboost_shap(const void* model, int64_t n, const int64_t* ptr, const int32_t* idx,
                   const float* val, int threads, double* out) {
  const Model& m = *static_cast<const Model*>(model);
  if (!m.has_stats) return 2;
  const int k = static_cast<int>(m.fids.size());
  double expected = m.init;
  int max_depth = 0;
  for (const Tree& t : m.trees) {
    const double root = cover(t, t.leaf_value.size() == 1 ? ~0 : 0);
    for (size_t i = 0; i < t.leaf_value.size(); ++i)
      expected += t.leaf_value[i] * static_cast<double>(t.leaf_count[i]) / root;
    if (t.leaf_value.size() > 1) max_depth = std::max(max_depth, tree_depth(t, 0));
  }
  // Rules for every path length up to the deepest leaf (a path has at most max_depth distinct
  // features).
  const int max_points = (max_depth + 1) / 2;
  std::vector<std::vector<double>> quad_nodes(max_points + 1), quad_weights(max_points + 1);
  for (int q = 1; q <= max_points; ++q) gauss_legendre(q, &quad_nodes[q], &quad_weights[q]);
  std::vector<int> zero_bins(k);
  for (int i = 0; i < k; ++i) zero_bins[i] = m.fs[i].zero_bin;
  const size_t width = static_cast<size_t>(max_depth) + 2;
#pragma omp parallel num_threads(threads)
  {
    std::vector<int> bins(k), feats(width);
    std::vector<double> z(width), o(width), f(width), prefix(width), acc(width);
#pragma omp for schedule(dynamic, 16)
    for (int64_t r = 0; r < n; ++r) {
      double* phi = out + r * (k + 1);
      std::fill(phi, phi + k + 1, 0.0);
      std::copy(zero_bins.begin(), zero_bins.end(), bins.begin());
      for (int64_t j = ptr[r]; j < ptr[r + 1]; ++j) {
        const int32_t c = idx[j];
        if (c >= 0 && c < m.m_cols && m.fpos[c] >= 0)
          bins[m.fpos[c]] = to_bin(m.fs[m.fpos[c]], val[j]);
      }
      for (const Tree& t : m.trees) {
        if (t.leaf_value.size() == 1) continue;
        ShapWalk walk{
            m,        t,        bins.data(), phi,           quad_nodes, quad_weights, feats.data(),
            z.data(), o.data(), f.data(),    prefix.data(), acc.data()};
        walk.walk(0, 0);
      }
      phi[k] = expected;
    }
  }
  return 0;
}

void* medsboost_load(const char* path) {
  std::ifstream in(path);
  if (!in) return nullptr;
  std::string tag;
  int version = 0;
  Model* m = new Model();
  size_t nf = 0, nt = 0;
  // "sparsegb" is the header of models saved before the rename (MEDS-Tab 0.4.0); the format is the
  // same. Version 2 adds node and leaf statistics (medsboost_save_ex with save_stats).
  if (!(in >> tag >> version) || (tag != "medsboost" && tag != "sparsegb") ||
      (version != 1 && version != 2)) {
    delete m;
    return nullptr;
  }
  m->has_stats = version == 2;
  in >> tag >> m->m_cols >> tag >> m->init >> tag >> nf;
  m->fids.resize(nf);
  m->fs.resize(nf);
  for (size_t i = 0; i < nf; ++i) {
    Feat& f = m->fs[i];
    in >> m->fids[i] >> f.nbin >> f.zero_bin;
    f.ub.resize(f.nbin);
    for (int k = 0; k < f.nbin; ++k) {
      std::string u;
      in >> u;
      f.ub[k] = (u == "inf") ? std::numeric_limits<float>::infinity() : std::stof(u);
    }
  }
  in >> tag >> nt;
  m->trees.resize(nt);
  for (Tree& t : m->trees) {
    size_t nn = 0, nl = 0;
    in >> tag >> nn >> nl;
    t.nodes.resize(nn);
    for (Node& tn : t.nodes) {
      in >> tn.feat >> tn.thr >> tn.left >> tn.right;
      if (m->has_stats) in >> tn.gain >> tn.hess >> tn.count;
    }
    t.leaf_value.resize(nl);
    for (double& v : t.leaf_value) in >> v;
    if (m->has_stats) {
      t.leaf_hess.resize(nl);
      for (double& v : t.leaf_hess) in >> v;
      t.leaf_count.resize(nl);
      for (int64_t& v : t.leaf_count) in >> v;
    }
  }
  if (!in) {
    delete m;
    return nullptr;
  }
  m->index();
  return m;
}

}  // extern "C"
