#pragma once
// P8: hybrid prompt path on top of P7.1 (decode unchanged).
//
// The prompt goes through the 35 layers in chunks of p8layout::M tokens. The
// four big projections of each layer (q, o, up_gate, down) run on the NPU
// (prefill.xclbin, src/flm_iq2/prefill_proj.*): each block of IQ2P codes is
// decoded once for all the chunk's tokens, with the fused decode layer's
// arithmetic per token (the same fp32 bits), reading the layer buffers the
// decode layer reads. Every other stage runs on the CPU in fp32 with bf16
// values where the layer stores bf16 (iron's layer reference.py): norms, RoPE,
// K/V (Q2_K/Q4_K) and the per-layer input gate/projection (IQ2_XXS) from the
// GGUF mapping (AVX-512 dots of P6), the BF16 per-layer-input down projection
// from the blob, causal attention with an exact softmax, GLU and layer scale. K/V rows land in the
// engine's caches in the decode layer's layout, so decode continues from them.
//
// FLM_P8_PREFILL=0 keeps P7.1's prompt path (one token at a time through the
// fused layers), for comparison.
#include "p7_overrides.hpp"
#include "p8_layout.h"
#include <immintrin.h>

namespace p8 {
using p7::clock_type;
using p7::ms_since;
inline void require(bool ok, const std::string& message) { if (!ok) throw std::runtime_error("P8: " + message); }
namespace L = p8layout;
constexpr int M = L::M, D = L::D, H = L::H, P = L::P;
constexpr float EPS = 1e-6f;
#define P8_TARGET __attribute__((target("avx512f,avx512vl,avx512bw,avx512dq,fma,f16c")))

inline float from_bits(uint16_t b) { uint32_t u = uint32_t(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }
/// bf16 bits of f, rounded to nearest even.
inline uint16_t to_bits(float f) {
  uint32_t u; std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40);
  u += 0x7fffu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}
inline float rb(float f) { return from_bits(to_bits(f)); }
template <class T> inline const uint16_t* bits_of(const T* p) { return reinterpret_cast<const uint16_t*>(p); }
template <class T> inline uint16_t* bits_of(T* p) { return reinterpret_cast<uint16_t*>(p); }
/// FLM_P8_DEBUG=1: per-layer statistics of token 0's intermediate values.
inline bool debug() { static const bool on = [] { const char* v = std::getenv("FLM_P8_DEBUG"); return v && *v == '1'; }(); return on; }
inline void stat(int layer, const char* name, const float* v, int n) {
  if (!debug()) return;
  double s = 0, mx = 0; int bad = 0;
  for (int i = 0; i < n; ++i) {
    uint32_t u; std::memcpy(&u, &v[i], 4);
    if ((u & 0x7f800000u) == 0x7f800000u) { ++bad; continue; } s += double(v[i]) * v[i]; mx = std::max(mx, double(std::fabs(v[i]))); }
  std::fprintf(stderr, "[P8DBG] layer=%d %s rms=%.6g max=%.6g nonfinite=%d first=%.6g,%.6g,%.6g\n", layer, name,
               std::sqrt(s / n), mx, bad, v[0], v[1], v[2]);
}
inline float gelu(float x) { return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))); }

struct State {
  npu_app_manager* manager = nullptr;
  npu_app app[4][4][2];  // [gemma4e_layer_type_t][q, o, up_gate, down][all M tokens, first M/2]
  buffer<uint16_t> a;
  buffer<float> c;
  bool enabled = false;
  double t_npu = 0, t_cpu = 0, t_kv = 0, t_attn = 0, t_pli = 0;
  size_t calls = 0;
};
inline std::unique_ptr<State>& storage() { static auto s = std::make_unique<State>(); return s; }
inline State& S() { return *storage(); }
enum Proj { Q = 0, O = 1, UP_GATE = 2, DOWN = 3 };

struct Spec {
  bool on = false;
  int min_ngram = 5, max_ngram = 8, min_draft = 4, max_draft = M / 2 - 1, cooldown_tokens = 8, cooldown = 0;
  bool full = false;            // the last verify was accepted whole: draft up to M - 1 next
  int fails = 0, ngram = 0;     // consecutive verifies that paid off badly; matched length of the last draft
  std::vector<int> hist;        // token at each position
  int base = -1, next = 0;      // pending chunk: position of toks[0]; next index to be consumed
  std::vector<int> toks;
  std::vector<float> h, emb;    // per pending position: final hidden state and token embedding
  struct Row { int layer, slot; std::vector<uint16_t> k, v; int pos; };
  std::vector<Row> saved;
  size_t verifies = 0, drafted = 0, accepted = 0, hits = 0;
  double verify_ms = 0, last_ms = 0;
};
inline Spec& SP() { static Spec s; return s; }
inline int env_int(const char* name, int fallback) {
  const char* v = std::getenv(name);
  return v && *v ? std::atoi(v) : fallback;
}


template <class E>
void load(E& e) {
  storage() = std::make_unique<State>();
  SP() = Spec{};
  const char* flag = std::getenv("FLM_P8_PREFILL");
  if (flag && std::string(flag) == "0") { header_print("P8", "PREFILL_PATH token_by_token (FLM_P8_PREFILL=0)"); return; }
  const std::string dir = utils::path_join(e.config.exec_path, "xclbins", e.config.model_name);
  S().manager = e.npu->register_xclbin(utils::path_join(dir, "prefill.xclbin"));
  static const char* names[4] = {"q", "o", "up_gate", "down"};
  size_t max_k = 0, max_n = 0;
  for (int t = 0; t < 4; ++t) {
    const auto& T = L::types[t];
    for (int p = 0; p < 4; ++p) {
      for (int half = 0; half < 2; ++half) {
        S().app[t][p][half] = S().manager->create_app();
        ::iron::load_sequence(S().app[t][p][half],
                              utils::path_join(dir, std::string(T.insts) + names[p] + (half ? "_half.bin" : ".bin")));
      }
    }
    max_k = std::max({max_k, size_t(D), size_t(T.dq), size_t(T.down_k)});
    max_n = std::max({max_n, size_t(D), size_t(T.dq), size_t(T.up_gate_n)});
  }
  S().a = S().manager->template create_bo_buffer<uint16_t>(max_k * M);
  S().c = S().manager->template create_bo_buffer<float>(max_n * M);
  for (int i = 0; i < int(e.num_hidden_layers); ++i) {
    const auto type = e.layer_types[i];
    const auto& T = L::types[int(type)];
    require(e.proj_weights[i].size() == T.blob, "layer blob size differs from the prefill sequences'");
    require(int(e.desc.get_pli_embed_offset(type)) == 3 * T.dh &&
                int(e.desc.get_layer_scale_offset(type)) == 3 * T.dh + 2 * P + D,
            "unexpected rope_rms layout");
    if (!T.skip) {
      const size_t rows = T.swa ? 512 : size_t(e.MAX_L);
      require(e.kv_caches[i].size() >= 2 * rows * T.dk, "kv cache smaller than the decode layout");
    }
  }
  S().enabled = true;
  header_print("P8", "PREFILL_PATH hybrid tokens_per_call=" + std::to_string(M));
  auto& s = SP();
  s = Spec{};
  s.on = env_int("FLM_P8_SPEC", 1) != 0;
  s.min_ngram = std::max(1, env_int("FLM_P8_SPEC_NGRAM", s.min_ngram));
  s.max_ngram = std::max(s.min_ngram, s.max_ngram);
  s.min_draft = std::max(1, env_int("FLM_P8_SPEC_MIN_DRAFT", s.min_draft));
  s.cooldown_tokens = std::max(0, env_int("FLM_P8_SPEC_COOLDOWN", s.cooldown_tokens));
  // Default: drafts of up to M/2 - 1 tokens, so a verify runs the half-cost sequences.
  s.max_draft = std::clamp(env_int("FLM_P8_SPEC_MAX_DRAFT", s.max_draft), 1, M - 1);
  s.min_draft = std::min(s.min_draft, s.max_draft);
  header_print("P8", std::string("SPEC_PATH ") + (s.on ? "prompt_lookup" : "off") + " min_ngram=" + std::to_string(s.min_ngram) +
                         " min_draft=" + std::to_string(s.min_draft) + " max_draft=" + std::to_string(s.max_draft) + " cooldown=" + std::to_string(s.cooldown_tokens));
}

/// Start y = W x for the chunk's tokens on the NPU (one call); project_finish waits and unpacks.
/// The CPU may do independent work in between.
template <class E>
auto project_start(E& e, int layer, int type, Proj p, const float* x, int count, int K) {
  const auto start = clock_type::now();
  uint16_t* a = S().a.data();
  for (int kb = 0; kb < K / 256; ++kb)
    for (int t = 0; t < M; ++t) {
      uint16_t* dst = a + (size_t(kb) * M + t) * 256;
      if (t < count) {
        const float* src = x + size_t(t) * K + kb * 256;
        for (int c = 0; c < 256; ++c) dst[c] = to_bits(src[c]);
      } else {
        std::memset(dst, 0, 256 * sizeof(uint16_t));
      }
    }
  S().a.sync_to_device();
  // Up to M/2 tokens: the sequence that computes only the first group of each core (half the cost).
  auto& app = S().app[type][p][count <= M / 2 ? 1 : 0];
  auto run = app.create_run(S().a, e.proj_weights[layer], S().c);
  run.start();
  S().t_npu += ms_since(start);
  return run;
}

/// y[t][0:N] = bf16(W x[t]) for t < count, once the call is done.
template <class Run>
void project_finish(Run& run, int count, int N, float* y) {
  const auto start = clock_type::now();
  flm::npu::wait_for_completion(run, "P8 prefill projection");
  S().c.sync_from_device();
  // C: [N/64][core of the band][band][M/2][32]; groups of G tokens alternate between the two cores.
  const float* c = S().c.data();
  constexpr int half = M / 2, G = L::G;
  for (int pair = 0; pair < N / 64; ++pair)
    for (int hf = 0; hf < 2; ++hf)
      for (int band = 0; band < 2; ++band)
        for (int tt = 0; tt < half; ++tt) {
          const int t = 2 * G * (tt / G) + hf * G + tt % G;
          if (t >= count) continue;
          const float* src = c + ((((size_t(pair) * 2 + hf) * 2 + band) * half + tt) * 32);
          float* dst = y + size_t(t) * N + pair * 64 + band * 32;
          for (int r = 0; r < 32; ++r) dst[r] = rb(src[r]);
        }
  S().t_npu += ms_since(start);
  ++S().calls;
}

template <class E>
void project(E& e, int layer, int type, Proj p, const float* x, int count, int K, int N, float* y) {
  auto run = project_start(e, layer, type, p, x, count, K);
  project_finish(run, count, N, y);
}

/// out = bf16(x * w * rsqrt(mean(x^2) + eps)); w may be null (the v norm).
inline void rms(const float* x, const float* w, int n, float* out) {
  double s = 0;
  for (int i = 0; i < n; ++i) s += double(x[i]) * x[i];
  const float r = float(1.0 / std::sqrt(s / n + EPS));
  for (int i = 0; i < n; ++i) out[i] = rb((w ? x[i] * w[i] : x[i]) * r);
}

/// Per-head norm then rotate-half RoPE, in place on one head of dh values.
inline void rope_head(float* x, const float* w, const float* cos, const float* sin, int dh) {
  std::vector<float> n(dh);
  rms(x, w, dh, n.data());
  const int h = dh / 2;
  for (int j = 0; j < h; ++j) {
    x[j] = rb(n[j] * cos[j] - n[j + h] * sin[j]);
    x[j + h] = rb(n[j] * sin[j] + n[j + h] * cos[j]);
  }
}

/// y[t][r] = bf16(sum_k W[r][k] x[t][k]) for a bf16 weight in 32 x 256 blocks,
/// row-block major (element k * 32 + m of block (i, j) is W[32 i + m][256 j + k]).
/// fp32 multiply-add over k in order, as the decode layer's bf16 projection.
P8_TARGET inline void bf16_mv(const uint8_t* wbytes, int rows, int cols, const float* x, int count, float* y) {
  const uint16_t* w = reinterpret_cast<const uint16_t*>(wbytes);
  const int nbc = cols / 256;
#pragma omp parallel for schedule(static) num_threads(8) collapse(2)
  for (int rbk = 0; rbk < rows / 32; ++rbk)
    for (int t = 0; t < count; ++t) {
      __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
      for (int j = 0; j < nbc; ++j) {
        const uint16_t* blk = w + (size_t(rbk) * nbc + j) * 8192;
        const float* xv = x + size_t(t) * cols + j * 256;
        for (int k = 0; k < 256; ++k) {
          const __m512 xk = _mm512_set1_ps(xv[k]);
          const __m512 w0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(blk + k * 32))), 16));
          const __m512 w1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(blk + k * 32 + 16))), 16));
          acc0 = _mm512_fmadd_ps(w0, xk, acc0);
          acc1 = _mm512_fmadd_ps(w1, xk, acc1);
        }
      }
      alignas(64) float o[32];
      _mm512_store_ps(o, acc0);
      _mm512_store_ps(o + 16, acc1);
      for (int m = 0; m < 32; ++m) y[size_t(t) * rows + rbk * 32 + m] = rb(o[m]);
    }
}

/// y[t][0:n] = bf16(W x[t]) for an IQ2_XXS, Q2_K or Q4_K GGUF tensor (CPU, AVX-512, as P6).
inline void gguf_mv(const std::string& name, const float* x, int count, int k, float* y, int n) {
  const auto t = p4full::S().source->weights.tensor(name);
  const int kind = int(t.type);
  require(kind == 16 || kind == 10 || kind == 12, "CPU weight must be IQ2_XXS, Q2_K or Q4_K: " + name);
  const size_t block_bytes = kind == 16 ? 66 : kind == 10 ? 84 : 144;
  require(int(t.row_count) == n && t.row_bytes == size_t(k / 256) * block_bytes, "unexpected shape: " + name);
  std::vector<float> sums(size_t(count) * (k / 16));
  for (int i = 0; i < count; ++i)
    for (int g = 0; g < k / 16; ++g) {
      float v = 0;
      for (int l = 0; l < 16; ++l) v += x[size_t(i) * k + g * 16 + l];
      sums[size_t(i) * (k / 16) + g] = v;
    }
  const uint8_t* base = t.bytes().data();
  const size_t blocks = k / 256;
#pragma omp parallel for schedule(static) num_threads(8) collapse(2)
  for (int i = 0; i < count; ++i)
    for (int r = 0; r < n; ++r) {
      const uint8_t* row = base + size_t(r) * t.row_bytes;
      const float* a = x + size_t(i) * k;
      const float* gs = sums.data() + size_t(i) * (k / 16);
      y[size_t(i) * n + r] = rb(kind == 16   ? kqavx::dot_iq2xxs(row, blocks, block_bytes, a)
                                : kind == 10 ? kqavx::dot_q2k(row, blocks, a, gs)
                                             : kqavx::dot_q4k(row, blocks, a, gs));
    }
}

template <class E>
void chunk(E& e, const int* ids, int count, int pos0, std::vector<std::vector<float>>& kc,
           std::vector<std::vector<float>>& vc, float* out_h = nullptr, float* out_emb = nullptr) {
  const int layers = int(e.num_hidden_layers);
  std::vector<float> h(size_t(M) * D), emb(size_t(M) * D), ple(size_t(M) * layers * P);
  // cos/sin of each token's position: [token][swa 128 | 128][global 256 | 256], as the engine sets them
  const int swa_layer = 0, global_layer = 4;
  const int dh_swa = L::types[int(e.layer_types[swa_layer])].dh, dh_glb = L::types[int(e.layer_types[global_layer])].dh;
  std::vector<float> rope_swa(size_t(M) * dh_swa), rope_glb(size_t(M) * dh_glb);
  for (int t = 0; t < count; ++t) {
    buffer<bf16> v = e.embedding->forward(ids[t]);
    for (int i = 0; i < D; ++i) h[size_t(t) * D + i] = emb[size_t(t) * D + i] = float(v[i]);
    buffer<bf16> pv = e.pli_embedding->forward(ids[t]);
    for (int i = 0; i < layers * P; ++i) ple[size_t(t) * layers * P + i] = float(pv[i]);
    e._set_rope_rms_weights(pos0 + t);
    const bf16* rs = e.rope_rms_weights[swa_layer].data();
    const bf16* rg = e.rope_rms_weights[global_layer].data();
    for (int j = 0; j < dh_swa; ++j) rope_swa[size_t(t) * dh_swa + j] = float(rs[j]);
    for (int j = 0; j < dh_glb; ++j) rope_glb[size_t(t) * dh_glb + j] = float(rg[j]);
  }
  std::vector<float> xn, q, o, op, h1, ug, act, dn, h2, tmp;
  for (int i = 0; i < layers; ++i) {
    const int type = int(e.layer_types[i]);
    const auto& T = L::types[type];
    const int dh = T.dh, dq = T.dq, n_ug = T.up_gate_n, inter = T.down_k;
    const int src = type == 3 ? int(e.last_global_kv_cache_layer_idx) : type == 2 ? int(e.last_swa_kv_cache_layer_idx) : i;
    const float* rope = T.swa ? rope_swa.data() : rope_glb.data();
    std::vector<float> wv(4 * D), rr(size_t(e.desc.get_layer_scale_offset(e.layer_types[i])) + 1);
    for (int k = 0; k < 4 * D; ++k) wv[k] = float(e.rms_weights[i][k]);
    for (size_t k = 0; k < rr.size(); ++k) rr[k] = float(e.rope_rms_weights[i][k]);
    const float *w_in = wv.data(), *w_post_attn = w_in + D, *w_pre_ff = w_in + 2 * D, *w_post_ff = w_in + 3 * D;
    const float *q_norm = rr.data() + dh, *k_norm = rr.data() + 2 * dh, *pli_norm = rr.data() + 3 * dh + P,
                *post_pli_norm = rr.data() + 3 * dh + 2 * P;
    const float layer_scale = rr.back();
    auto cpu = clock_type::now();
    xn.assign(size_t(M) * D, 0.0f);
    for (int t = 0; t < count; ++t) rms(&h[size_t(t) * D], w_in, D, &xn[size_t(t) * D]);
    S().t_cpu += ms_since(cpu);

    stat(i, "h_in", h.data(), D);
    stat(i, "xn", xn.data(), D);
    q.assign(size_t(M) * dq, 0.0f);
    auto q_run = project_start(e, i, type, Q, xn.data(), count, D);

    // K/V on the CPU while the NPU computes q.
    cpu = clock_type::now();
    if (!T.skip) {
      const auto kv0 = clock_type::now();
      auto& K = kc[i]; auto& V = vc[i];
      K.assign(size_t(M) * dh, 0.0f); V.assign(size_t(M) * dh, 0.0f);
      gguf_mv("blk." + std::to_string(i) + ".attn_k.weight", xn.data(), count, D, K.data(), dh);
      gguf_mv("blk." + std::to_string(i) + ".attn_v.weight", xn.data(), count, D, V.data(), dh);
      for (int t = 0; t < count; ++t) {
        rope_head(&K[size_t(t) * dh], k_norm, rope + size_t(t) * dh, rope + size_t(t) * dh + dh / 2, dh);
        tmp.assign(dh, 0.0f);
        rms(&V[size_t(t) * dh], nullptr, dh, tmp.data());
        std::copy(tmp.begin(), tmp.end(), V.begin() + size_t(t) * dh);
      }
      S().t_kv += ms_since(kv0);
    }
    S().t_cpu += ms_since(cpu);
    project_finish(q_run, count, dq, q.data());
    stat(i, "q_proj", q.data(), dq);
    cpu = clock_type::now();
    for (int t = 0; t < count; ++t)
      for (int hh = 0; hh < H; ++hh)
        rope_head(&q[size_t(t) * dq + hh * dh], q_norm, rope + size_t(t) * dh, rope + size_t(t) * dh + dh / 2, dh);

    // Causal attention (one kv head): cached positions from the engine's cache,
    // this chunk's from kc/vc (written to the cache after the chunk).
    const auto attn0 = clock_type::now();
    o.assign(size_t(M) * dq, 0.0f);
    {
      const bool swa = T.swa;
      const size_t rows = swa ? 512 : size_t(e.MAX_L);
      const uint16_t* cache = bits_of(e.kv_caches[src].data());
      const float* Kc = kc[src].data();
      const float* Vc = vc[src].data();
#pragma omp parallel for schedule(dynamic) num_threads(8) collapse(2)
      for (int t = 0; t < count; ++t)
        for (int hh = 0; hh < H; ++hh) {
          const int p = pos0 + t;
          const int lo = swa ? std::max(0, p - 511) : 0;
          const float* qv = &q[size_t(t) * dq + hh * dh];
          std::vector<float> s(p - lo + 1);
          float mx = -3.0e38f;
          for (int j = lo; j <= p; ++j) {
            float acc = 0;
            if (j < pos0) {
              const uint16_t* kr = cache + (swa ? size_t(j % 512) : size_t(j)) * dh;
              for (int d = 0; d < dh; ++d) acc += qv[d] * from_bits(kr[d]);
            } else {
              const float* kr = Kc + size_t(j - pos0) * dh;
              for (int d = 0; d < dh; ++d) acc += qv[d] * kr[d];
            }
            s[j - lo] = acc;
            mx = std::max(mx, acc);
          }
          double den = 0;
          std::vector<double> y(dh, 0.0);
          for (int j = lo; j <= p; ++j) {
            const double w = std::exp(double(s[j - lo]) - mx);
            den += w;
            if (j < pos0) {
              const uint16_t* vr = cache + rows * dh + (swa ? size_t(j % 512) : size_t(j)) * dh;
              for (int d = 0; d < dh; ++d) y[d] += w * from_bits(vr[d]);
            } else {
              const float* vr = Vc + size_t(j - pos0) * dh;
              for (int d = 0; d < dh; ++d) y[d] += w * vr[d];
            }
          }
          float* ov = &o[size_t(t) * dq + hh * dh];
          for (int d = 0; d < dh; ++d) ov[d] = rb(float(y[d] / den));
        }
    }
    S().t_attn += ms_since(attn0);
    stat(i, "q_rope", q.data(), dq);
    stat(i, "k", kc[src].data(), dh);
    stat(i, "v", vc[src].data(), dh);
    stat(i, "attn", o.data(), dq);
    S().t_cpu += ms_since(cpu);

    op.assign(size_t(M) * D, 0.0f);
    auto o_run = project_start(e, i, type, O, o.data(), count, dq);
    // The per-layer input's down projection reads only the embeddings: on the CPU while the NPU computes o.
    const auto pli_a = clock_type::now();
    std::vector<float> pd(size_t(M) * P, 0.0f);
    bf16_mv(e.proj_weights[i].data() + T.pli_down_off, T.pli_rows, T.pli_cols, emb.data(), count, pd.data());
    S().t_pli += ms_since(pli_a);
    S().t_cpu += ms_since(pli_a);
    project_finish(o_run, count, D, op.data());

    cpu = clock_type::now();
    h1.assign(size_t(M) * D, 0.0f); xn.assign(size_t(M) * D, 0.0f); tmp.assign(D, 0.0f);
    for (int t = 0; t < count; ++t) {
      rms(&op[size_t(t) * D], w_post_attn, D, tmp.data());
      for (int k = 0; k < D; ++k) h1[size_t(t) * D + k] = rb(h[size_t(t) * D + k] + tmp[k]);
      rms(&h1[size_t(t) * D], w_pre_ff, D, &xn[size_t(t) * D]);
    }
    S().t_cpu += ms_since(cpu);

    stat(i, "o_proj", op.data(), D);
    stat(i, "h1", h1.data(), D);
    ug.assign(size_t(M) * n_ug, 0.0f);
    project(e, i, type, UP_GATE, xn.data(), count, D, n_ug, ug.data());

    cpu = clock_type::now();
    // Each GLU_SLICE rows of up_gate: GLU_SLICE/2 up values, then GLU_SLICE/2 gate values.
    act.assign(size_t(M) * inter, 0.0f);
    constexpr int half = L::GLU_SLICE / 2;
#pragma omp parallel for schedule(static) num_threads(8)
    for (int t = 0; t < count; ++t)
      for (int sl = 0; sl < n_ug / L::GLU_SLICE; ++sl)
        for (int j = 0; j < half; ++j) {
          const float up = ug[size_t(t) * n_ug + sl * L::GLU_SLICE + j];
          const float gate = ug[size_t(t) * n_ug + sl * L::GLU_SLICE + half + j];
          act[size_t(t) * inter + sl * half + j] = rb(gelu(gate) * up);
        }
    S().t_cpu += ms_since(cpu);

    stat(i, "up_gate", ug.data(), n_ug);
    stat(i, "act", act.data(), inter);
    dn.assign(size_t(M) * D, 0.0f);
    project(e, i, type, DOWN, act.data(), count, inter, D, dn.data());

    cpu = clock_type::now();
    h2.assign(size_t(M) * D, 0.0f);
    for (int t = 0; t < count; ++t) {
      rms(&dn[size_t(t) * D], w_post_ff, D, tmp.data());
      for (int k = 0; k < D; ++k) h2[size_t(t) * D + k] = rb(h1[size_t(t) * D + k] + tmp[k]);
    }
    // Per-layer input: bf16(norm(bf16(W_down emb) * s_in) + per-layer embedding) * s_proj
    const auto pli0 = clock_type::now();
    std::vector<float> pg(size_t(M) * P, 0.0f), pu(size_t(M) * D, 0.0f), pin(size_t(M) * P, 0.0f);
    // inp_gate and proj are IQ2_XXS (IQ2P blocks in the blob): from the GGUF mapping on the CPU.
    gguf_mv("blk." + std::to_string(i) + ".inp_gate.weight", h2.data(), count, D, pg.data(), P);
    const float s_in = rb(L::PLI_INPUT_SCALE), s_proj = rb(L::PLI_PROJECTION_SCALE);
    std::vector<float> pn(P);
    for (int t = 0; t < count; ++t) {
      float* v = &pd[size_t(t) * P];
      for (int k = 0; k < P; ++k) v[k] = rb(v[k] * s_in);
      rms(v, pli_norm, P, pn.data());
      const float* pe = &ple[(size_t(t) * layers + i) * P];
      for (int k = 0; k < P; ++k) {
        const float pli = rb(rb(pn[k] + pe[k]) * s_proj);
        pin[size_t(t) * P + k] = rb(pli * gelu(pg[size_t(t) * P + k]));
      }
    }
    gguf_mv("blk." + std::to_string(i) + ".proj.weight", pin.data(), count, P, pu.data(), D);
    stat(i, "down", dn.data(), D);
    stat(i, "h2", h2.data(), D);
    stat(i, "pli_down", pd.data(), P);
    stat(i, "pli_gate", pg.data(), P);
    stat(i, "pli_in", pin.data(), P);
    stat(i, "pli_up", pu.data(), D);
    S().t_pli += ms_since(pli0);
    for (int t = 0; t < count; ++t) {
      rms(&pu[size_t(t) * D], post_pli_norm, D, tmp.data());
      for (int k = 0; k < D; ++k) h[size_t(t) * D + k] = rb(rb(h2[size_t(t) * D + k] + tmp[k]) * layer_scale);
    }
    S().t_cpu += ms_since(cpu);
    stat(i, "out", h.data(), D);
    if (debug()) std::fprintf(stderr, "[P8DBG] layer=%d layer_scale=%g w_in0=%g q_norm0=%g\n", i, layer_scale, w_in[0], q_norm[0]);
  }
  // The chunk's K/V rows into the caches, where the decode layer reads them.
  for (int i = 0; i < layers; ++i) {
    const auto& T = L::types[int(e.layer_types[i])];
    if (T.skip) continue;
    const size_t rows = T.swa ? 512 : size_t(e.MAX_L);
    uint16_t* cache = bits_of(e.kv_caches[i].data());
    for (int t = 0; t < count; ++t) {
      const int p = pos0 + t;
      const size_t r = T.swa ? size_t(p % 512) : size_t(p);
      for (int d = 0; d < T.dh; ++d) {
        cache[r * T.dh + d] = to_bits(kc[i][size_t(t) * T.dh + d]);
        cache[rows * T.dh + r * T.dh + d] = to_bits(vc[i][size_t(t) * T.dh + d]);
      }
    }
    e.kv_caches[i].sync_to_device();
  }
  if (out_h) std::copy(h.begin(), h.begin() + size_t(count) * D, out_h);
  if (out_emb) std::copy(emb.begin(), emb.begin() + size_t(count) * D, out_emb);
  // The last token's hidden state, and its embedding (x[2D:3D]), as the fused layers leave them.
  bf16* x = e.x.data();
  for (int k = 0; k < D; ++k) {
    x[k] = bf16(h[size_t(count - 1) * D + k]);
    x[2 * D + k] = bf16(emb[size_t(count - 1) * D + k]);
  }
}

// ---------------------------------------------------------------------------
// Speculative decode by prompt lookup (P8.5).
//
// The server still calls forward(token) once per token. When the tokens seen
// so far (prompt and output) end with an n-gram that occurred before, the
// tokens that followed it are a draft. The current token and the draft go
// through the hybrid path as one chunk: K/V rows of every position land in the
// caches and the final hidden state of each position is kept. forward() of the
// next token returns its kept state (head only) if the server picked the
// drafted token; otherwise the pending positions are dropped and decode goes
// on through the fused layers. Sliding-window rows a draft position overwrote
// in the 512-row ring (context > 512) are restored when it is dropped.
// FLM_P8_SPEC=0 turns it off; FLM_P8_SPEC_NGRAM, _MIN_DRAFT and _COOLDOWN tune it.
/// Drop the pending positions from `from` on: restore the ring rows they overwrote.
template <class E>
void resolve(E& e, int from) {
  auto& s = SP();
  if (s.base < 0) return;
  const int consumed = s.next - 1, drafted = int(s.toks.size()) - 1;
  std::vector<bool> touched(e.num_hidden_layers, false);
  for (const auto& r : s.saved) {
    if (r.pos < from) continue;
    const auto& T = L::types[int(e.layer_types[r.layer])];
    const size_t rows = T.swa ? 512 : size_t(e.MAX_L);
    uint16_t* cache = bits_of(e.kv_caches[r.layer].data());
    std::memcpy(cache + size_t(r.slot) * T.dh, r.k.data(), T.dh * 2);
    std::memcpy(cache + rows * T.dh + size_t(r.slot) * T.dh, r.v.data(), T.dh * 2);
    touched[r.layer] = true;
  }
  for (int i = 0; i < int(e.num_hidden_layers); ++i) if (touched[i]) e.kv_caches[i].sync_to_device();
  s.accepted += consumed;
  s.full = drafted > 0 && consumed == drafted;
  // A verify of up to 8 tokens costs ~2-3 decode steps: back off after the ones that did not pay.
  if (consumed >= 3) s.fails = 0;
  else s.cooldown = std::min(s.cooldown_tokens << std::min(s.fails++, 4), 128);
  header_print("P8", "SPEC ngram=" + std::to_string(s.ngram) + " drafted=" + std::to_string(drafted) + " accepted=" + std::to_string(consumed) +
                         " verifies=" + std::to_string(s.verifies) + " total_drafted=" + std::to_string(s.drafted) +
                         " total_accepted=" + std::to_string(s.accepted) + " verify_ms_total=" + std::to_string(s.verify_ms) +
                         " last_ms=" + std::to_string(s.last_ms) + " last_npu_ms=" + std::to_string(S().t_npu) +
                         " last_cpu_ms=" + std::to_string(S().t_cpu) + " last_kv_ms=" + std::to_string(S().t_kv) +
                         " last_attn_ms=" + std::to_string(S().t_attn) + " last_pli_ms=" + std::to_string(S().t_pli));
  s.base = -1; s.next = 0; s.toks.clear(); s.saved.clear();
}

/// The continuation of the most recent earlier occurrence of the history's last n-gram.
inline std::vector<int> lookup(const std::vector<int>& hist, int max_draft) {
  auto& s = SP();
  const int n = int(hist.size());
  // After a verify that did not pay, only the longest matches (copied text) qualify.
  const int min_g = s.fails > 0 ? s.max_ngram : s.min_ngram;
  for (int g = std::min(s.max_ngram, n - 1); g >= min_g; --g) {
    const int* pat = hist.data() + n - g;
    for (int i = n - g - 1; i >= 0; --i) {
      if (!std::equal(pat, pat + g, hist.data() + i)) continue;
      const int from = i + g, to = std::min(n, from + max_draft);
      if (to > from) { s.ngram = g; return std::vector<int>(hist.begin() + from, hist.begin() + to); }
    }
  }
  return {};
}

template <class E>
buffer<bf16> verify(E& e, int id, const std::vector<int>& draft) {
  auto& s = SP();
  const auto start = clock_type::now();
  const int pos = e.current_context_length, layers = int(e.num_hidden_layers);
  std::vector<int> ids{id};
  ids.insert(ids.end(), draft.begin(), draft.end());
  const int count = int(ids.size());
  for (int i = 0; i < layers; ++i)
    if (!L::types[int(e.layer_types[i])].skip) e.kv_caches[i].sync_from_device();
  // Rows the draft positions will overwrite: restored if the draft is dropped, so the
  // cache holds what decode without speculation would have (in the 512-row ring
  // those rows may still be in the attention window).
  for (int t = 1; t < count; ++t) {
    const int p = pos + t;
    for (int i = 0; i < layers; ++i) {
      const auto& T = L::types[int(e.layer_types[i])];
      if (T.skip) continue;
      const size_t rows = T.swa ? 512 : size_t(e.MAX_L);
      const uint16_t* cache = bits_of(e.kv_caches[i].data());
      Spec::Row r{i, T.swa ? p % 512 : p, {}, {}, p};
      r.k.assign(cache + size_t(r.slot) * T.dh, cache + size_t(r.slot + 1) * T.dh);
      r.v.assign(cache + rows * T.dh + size_t(r.slot) * T.dh, cache + rows * T.dh + size_t(r.slot + 1) * T.dh);
      s.saved.push_back(std::move(r));
    }
  }
  S().t_npu = S().t_cpu = S().t_kv = S().t_attn = S().t_pli = 0;
  S().calls = 0;
  std::vector<std::vector<float>> kc(layers), vc(layers);
  s.h.assign(size_t(count) * D, 0.0f);
  s.emb.assign(size_t(count) * D, 0.0f);
  chunk(e, ids.data(), count, pos, kc, vc, s.h.data(), s.emb.data());
  s.base = pos; s.next = 1; s.toks = ids;
  ++s.verifies; s.drafted += draft.size();
  bf16* x = e.x.data();
  for (int k = 0; k < D; ++k) { x[k] = bf16(s.h[k]); x[2 * D + k] = bf16(s.emb[k]); }
  e.x.sync_to_device();
  e.set_context_length(pos + 1);
  const double ms = ms_since(start);
  s.verify_ms += ms;
  s.last_ms = ms;
  p7::S().t_layers += ms;
  return e.get_logits(e.x);
}

template <class E>
buffer<bf16> forward(E& e, int id) {
  auto& s = SP();
  if (!s.on) return p7::forward(e, id);
  const int pos = e.current_context_length;
  s.hist.resize(pos, -1);
  if (s.base >= 0 && pos == s.base + s.next && s.next < int(s.toks.size()) && s.toks[s.next] == id) {
    // The server picked the drafted token: its state is already computed.
    const float* h = s.h.data() + size_t(s.next) * D;
    const float* em = s.emb.data() + size_t(s.next) * D;
    bf16* x = e.x.data();
    for (int k = 0; k < D; ++k) { x[k] = bf16(h[k]); x[2 * D + k] = bf16(em[k]); }
    e.x.sync_to_device();
    ++s.next; ++s.hits;
    s.hist.push_back(id);
    e.set_context_length(pos + 1);
    if (s.next == int(s.toks.size())) resolve(e, pos + 1);
    return e.get_logits(e.x);
  }
  resolve(e, pos);
  s.hist.push_back(id);
  const int room = int(e.MAX_L) - pos - 1;
  std::vector<int> draft;
  if (s.cooldown > 0) --s.cooldown;
  else draft = lookup(s.hist, std::min(s.full ? M - 1 : s.max_draft, room));
  if (int(draft.size()) >= s.min_draft) return verify(e, id, draft);
  return p7::forward(e, id);
}

template <class E>
buffer<bf16> prefill(E& e, std::vector<int>& ids) {
  if (!S().enabled) return p7::prefill(e, ids);
  {
    auto& s = SP();
    resolve(e, e.current_context_length);
    s.hist.resize(e.current_context_length, -1);
    s.hist.insert(s.hist.end(), ids.begin(), ids.end());
    s.cooldown = 0; s.fails = 0; s.full = false;
  }
  require(!ids.empty(), "Empty prompt");
  const int pos0 = e.current_context_length, n = int(ids.size());
  require(pos0 + n <= int(e.MAX_L), "prompt past the context");
  header_print("P8", "PREFILL tokens=" + std::to_string(n) + " context=" + std::to_string(pos0));
  const auto start = clock_type::now();
  S().t_npu = S().t_cpu = S().t_kv = S().t_attn = S().t_pli = 0;
  S().calls = 0;
  const int layers = int(e.num_hidden_layers);
  // The decode layer wrote earlier rows on the device: see them before reading.
  if (pos0 > 0)
    for (int i = 0; i < layers; ++i)
      if (!L::types[int(e.layer_types[i])].skip) e.kv_caches[i].sync_from_device();
  std::vector<std::vector<float>> kc(layers), vc(layers);
  for (int c0 = 0; c0 < n; c0 += M) chunk(e, ids.data() + c0, std::min(M, n - c0), pos0 + c0, kc, vc);
  e.x.sync_to_device();
  e.set_context_length(pos0 + n);
  const double total = ms_since(start);
  header_print("P8", "PREFILL_TIME tokens=" + std::to_string(n) + " total_ms=" + std::to_string(total) +
                         " npu_ms=" + std::to_string(S().t_npu) + " npu_calls=" + std::to_string(S().calls) +
                         " cpu_ms=" + std::to_string(S().t_cpu) + " kv_ms=" + std::to_string(S().t_kv) +
                         " attn_ms=" + std::to_string(S().t_attn) + " pli_ms=" + std::to_string(S().t_pli) +
                         " tok_per_s=" + std::to_string(n / (total / 1000.0)));
  p7::S().prompt_tokens = n;
  return e.get_logits(e.x);
}
}  // namespace p8
