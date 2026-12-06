#pragma once
// P7: single-token decode through FastFlowLM's fused Gemma 4 decode layer (one
// NPU dispatch per layer, 35 per token in one runlist), with the layer kernel
// reading GGUF blocks transcoded without loss (IQ2P, src/flm_iq2/iq2p.h).
// Prompt tokens take the same path one at a time. Embeddings (Q5_K rows),
// norms and the Q5_K head read the GGUF mapping, as in P4/P4.1.
#include "p4_full_overrides.hpp"
#include "p6_kquant_avx512.hpp"
#include "layer_global.h"
#include "layer_global_skip.h"
#include "layer_swa.h"
#include "layer_swa_skip.h"
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <optional>
#include "npu_utils/runtime_wait.hpp"

namespace p7 {
inline void require(bool ok, const std::string& message) { if (!ok) throw std::runtime_error("P7: " + message); }
using clock_type = std::chrono::steady_clock;
inline double ms_since(clock_type::time_point t) {
  return std::chrono::duration<double, std::milli>(clock_type::now() - t).count();
}

struct State {
  npu_app layer[4];             // indexed by gemma4e_layer_type_t
  std::vector<int32_t> params[4];  // (context_len, max_l) of each app's sequence
  bool loaded = false;
  size_t tokens = 0, prompt_tokens = 0;
  double t_embed = 0, t_layers = 0, t_head = 0;
};
inline std::unique_ptr<State>& storage() { static auto s = std::make_unique<State>(); return s; }
inline State& S() { return *storage(); }

inline std::string weights_dir() {
  const char* dir = std::getenv("FLM_P7_WEIGHTS");
  require(dir && *dir, "P7 needs FLM_P7_WEIGHTS (directory of blk.NN.iq2p)");
  return dir;
}
inline std::string blob_path(int layer) {
  char name[32];
  std::snprintf(name, sizeof name, "/blk.%02d.iq2p", layer);
  return weights_dir() + name;
}
/// The engine allocates each layer's proj buffer with this size: the blob's.
inline size_t proj_bytes(int layer) {
  std::error_code error;
  const auto size = std::filesystem::file_size(blob_path(layer), error);
  require(!error && size > 0 && size % 1024 == 0, "Missing or invalid P7 layer blob: " + blob_path(layer));
  return size;
}

/// The app of a layer type with its instruction sequence for (L, max_l).
inline npu_app& layer_app(int type, int L, int max_l) {
  std::vector<int32_t> want{L, max_l};
  if (S().params[type] != want) {
    std::optional<std::vector<uint32_t>> words;
    switch (type) {
      // gemma4e_layer_type_t: bit 0 global, bit 1 skip (the enum is declared after this header)
      case 1: words = p7seq::layer_global::generate_txn_main_sequence(L, max_l); break;
      case 0: words = p7seq::layer_swa::generate_txn_main_sequence(L, max_l); break;
      case 3: words = p7seq::layer_global_skip::generate_txn_main_sequence(L, max_l); break;
      case 2: words = p7seq::layer_swa_skip::generate_txn_main_sequence(L, max_l); break;
      default: require(false, "Unknown layer type");
    }
    require(words.has_value(), "P7 layer sequence refused at context " + std::to_string(L));
    S().layer[type].seq()->from_vector(*words);
    S().params[type] = want;
  }
  return S().layer[type];
}

/// After the P4 vector loading: layer blobs into the proj buffers, the layer
/// scale into rope_rms (the fused layer reads it there), and the layer apps.
template <class E>
void load(E& e) {
  storage() = std::make_unique<State>();
  for (int t = 0; t < 4; ++t) S().layer[t] = e.layer_app_manager->create_app();
  size_t total = 0;
  for (int i = 0; i < int(e.num_hidden_layers); ++i) {
    const auto type = e.layer_types[i];
    auto& proj = e.proj_weights[i];
    const size_t size = proj_bytes(i);
    require(proj.size() == size, "P7 proj buffer and blob sizes differ");
    std::ifstream file(blob_path(i), std::ios::binary);
    require(bool(file.read(reinterpret_cast<char*>(proj.data()), size)), "Cannot read P7 layer blob");
    proj.sync_to_device();
    total += size;
    bf16* scale = e.rope_rms_weights[i].data() + e.desc.get_layer_scale_offset(type);
    // MIN_BF16_PAD (gemma4e_npu_def.hpp) is 32: zero the vector the kernel reads behind the scale
    std::memset(scale, 0, (1 + 32) * sizeof(bf16));
    scale[0] = bf16(e.layer_scale[i]);
    e.rope_rms_weights[i].sync_to_device();
  }
  // The head reads the whole Q5_K token table every token: fault it in now.
  {
    const auto table = p4full::S().source->weights.tensor("token_embd.weight");
    volatile uint8_t sink = 0;
    for (size_t i = 0; i < table.size; i += 4096) sink = sink + table.bytes()[i];
  }
  S().loaded = true;
  header_print("P7", "WEIGHTS_LOADED layers=" + std::to_string(e.num_hidden_layers) + " proj_bytes=" + std::to_string(total) +
                         " source=GGUF_IQ2P");
}

/// One token through the 35 fused layers; the hidden state is left in e.x (device and host).
template <class E>
void layers(E& e, int id) {
  require(S().loaded, "P7 weights are not loaded");
  auto start = clock_type::now();
  e._process_embedding(id);
  const int L = e.current_context_length;
  e._set_rope_rms_weights(L);
  S().t_embed += ms_since(start);
  start = clock_type::now();
  const bool runlist = !e.npu->is_preemption_enabled();
  if (runlist) e.layers_run.reset();
  for (int i = 0; i < int(e.num_hidden_layers); ++i) {
    const int type = int(e.layer_types[i]);
    auto& kv = type == 3 ? e.kv_caches[e.last_global_kv_cache_layer_idx]
               : type == 2 ? e.kv_caches[e.last_swa_kv_cache_layer_idx]
                           : e.kv_caches[i];
    auto& app = layer_app(type, L, e.MAX_L);
    if (runlist)
      e.layers_run.add(app.create_run(e.x, e.proj_weights[i], e.rms_weights[i], e.rope_rms_weights[i], kv));
    else
      require(app(e.x, e.proj_weights[i], e.rms_weights[i], e.rope_rms_weights[i], kv) == ERT_CMD_STATE_COMPLETED,
              "P7 layer dispatch failed");
  }
  if (runlist) {
    e.layers_run.execute();
    flm::npu::wait_for_completion(e.layers_run, "P7 layer runlist");
  }
  e.x.sync_from_device();
  S().t_layers += ms_since(start);
  e.set_context_length(L + 1);
}

#define P7_BF_TARGET __attribute__((target("avx512f,avx512vl,avx512bw,avx512dq,avx512bf16,fma,f16c")))
/// One Q5_K row (blocks of 256) times bf16 activations. Codes 0..31 become
/// exact bf16 values (a 32-entry table), every product is exact and dpbf16
/// sums pairs in fp32; then factor * sum - offset * sum(a), per 32-weight group.
P7_BF_TARGET inline float dot_q5k_bf16(const uint8_t* row, size_t blocks, const uint16_t* a, const float* gs32) {
  alignas(64) static const uint16_t codes[32] = {
      0x0000, 0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0, 0x40e0, 0x4100, 0x4110, 0x4120,
      0x4130, 0x4140, 0x4150, 0x4160, 0x4170, 0x4180, 0x4188, 0x4190, 0x4198, 0x41a0, 0x41a8,
      0x41b0, 0x41b8, 0x41c0, 0x41c8, 0x41d0, 0x41d8, 0x41e0, 0x41e8, 0x41f0, 0x41f8};
  const __m512i table = _mm512_load_si512(codes);
  const __m512i lo4 = _mm512_set1_epi16(15), sixteen = _mm512_set1_epi16(16);
  __m512 acc = _mm512_setzero_ps();
  float offs = 0;
  for (size_t kb = 0; kb < blocks; ++kb) {
    const uint8_t* p = row + kb * 176;
    const uint16_t* ab = a + kb * 256;
    const float d = kqavx::half_to_float(p), m = kqavx::half_to_float(p + 2);
    const uint8_t* sc6 = p + 4;
    const __m512i qh = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(p + 16)));
    for (int j = 0; j < 4; ++j) {
      const __m512i q = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(p + 48 + j * 32)));
      for (int h = 0; h < 2; ++h) {
        const int g = 2 * j + h;
        const int sc = g < 4 ? sc6[g] & 63 : (sc6[g + 4] & 15) | ((sc6[g - 4] >> 6) << 4);
        const int mn = g < 4 ? sc6[g + 4] & 63 : (sc6[g + 4] >> 4) | ((sc6[g] >> 6) << 4);
        __m512i v = h ? _mm512_srli_epi16(q, 4) : _mm512_and_si512(q, lo4);
        v = _mm512_mask_add_epi16(v, _mm512_test_epi16_mask(qh, _mm512_set1_epi16(1 << g)), v, sixteen);
        const __m512i w = _mm512_permutexvar_epi16(v, table);
        const __m512 s = _mm512_dpbf16_ps(_mm512_setzero_ps(), (__m512bh)w, (__m512bh)_mm512_loadu_si512(ab + g * 32));
        acc = _mm512_fmadd_ps(s, _mm512_set1_ps(d * float(sc)), acc);
        offs += (m * float(mn)) * gs32[kb * 8 + g];
      }
    }
  }
  return _mm512_reduce_add_ps(acc) - offs;
}

/// Logits of the normalized hidden state: the Q5_K token table on the CPU.
inline void head(buffer<bf16>& normalized, buffer<bf16>& logits, float cap) {
  const auto start = clock_type::now();
  const auto t = p4full::S().source->weights.tensor("token_embd.weight");
  require(t.type == 13 && t.row_bytes == 6 * 176 && t.row_count == 262144, "Unexpected token_embd.weight");
  constexpr size_t k = 1536, blocks = k / 256;
  alignas(64) uint16_t a[k];
  float gs32[k / 32];
  std::memcpy(a, normalized.data(), sizeof a);
  for (size_t g = 0; g < k / 32; ++g) {
    float v = 0;
    for (size_t l = 0; l < 32; ++l) v += float(normalized[g * 32 + l]);
    gs32[g] = v;
  }
  const uint8_t* base = t.bytes().data();
  bf16* out = logits.data();
#pragma omp parallel for schedule(static) num_threads(8)
  for (size_t row = 0; row < t.row_count; ++row) {
    float value = float(bf16(dot_q5k_bf16(base + row * t.row_bytes, blocks, a, gs32)));
    if (cap > 0) value = cap * std::tanh(value / cap);
    out[row] = bf16(value);
  }
  S().t_head += ms_since(start);
  ++S().tokens;
  header_print("P7", "TIME token=" + std::to_string(S().tokens) + " prompt_tokens=" + std::to_string(S().prompt_tokens) +
                         " embed_ms=" + std::to_string(S().t_embed) + " layers_ms=" + std::to_string(S().t_layers) +
                         " head_ms=" + std::to_string(S().t_head));
  S().t_embed = S().t_layers = S().t_head = 0;
  S().prompt_tokens = 0;
  header_print("P4FULL", "TOKEN_LOGITS_DONE projections=0 dequant_batches=0 state=4");
}

template <class E>
buffer<bf16> forward(E& e, int id) {
  layers(e, id);
  return e.get_logits(e.x);
}

template <class E>
buffer<bf16> prefill(E& e, std::vector<int>& ids) {
  require(!ids.empty(), "Empty prompt");
  header_print("P7", "PREFILL tokens=" + std::to_string(ids.size()) + " context=" + std::to_string(e.current_context_length));
  for (int id : ids) layers(e, id);
  S().prompt_tokens = ids.size();
  return e.get_logits(e.x);
}
}  // namespace p7
