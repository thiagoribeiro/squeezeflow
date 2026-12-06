#pragma once

// Keep the validated P0 prefill. Only the decode layer image/sequences change.
#include "overrides.hpp"
#include "p35_layer_types.hpp"
#include "p35_layer_global.h"
#include "p35_layer_swa.h"
#include "p35_layer_global_skip.h"
#include "p35_layer_swa_skip.h"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <optional>

namespace p35engine {
struct Dynamic {
  npu_app app;
  std::vector<int32_t> params;
};
struct State {
  npu_app_manager* manager = nullptr;
  std::array<Dynamic, 4> layers;
  std::string capture;
  bool captured = false;
  size_t completed = 0;
};
inline std::unique_ptr<State>& storage() {
  static auto state = std::make_unique<State>();
  return state;
}
inline State& S() { return *storage(); }

struct Sequences {
  static auto swa(int context, int max_l) { return ::iron::seq::p35_layer_swa::generate_txn_main_sequence(context, max_l); }
  static auto global(int context, int max_l) { return ::iron::seq::p35_layer_global::generate_txn_main_sequence(context, max_l); }
  static auto swa_skip(int context, int max_l) { return ::iron::seq::p35_layer_swa_skip::generate_txn_main_sequence(context, max_l); }
  static auto global_skip(int context, int max_l) { return ::iron::seq::p35_layer_global_skip::generate_txn_main_sequence(context, max_l); }
};

template <class F>
decltype(auto) observed(const char* stage, F&& function) {
  try { return function(); }
  catch (const std::exception& error) {
    header_print("P35ENGINE", "ERROR stage=" + std::string(stage) + " message=" + error.what());
    throw;
  }
}

template <class Npu, class Config>
void init(Npu* npu, const Config& config) {
  storage() = std::make_unique<State>();
  ::iron::engine_init(npu, config);
  // The engine registers the same path later, so the runlist and every
  // overridden layer use the same hardware context.
  S().manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "layer.xclbin"));
  for (auto& layer : S().layers) layer.app = S().manager->create_app();
  const char* capture = std::getenv("FLM_P35_CAPTURE_DIR");
  S().capture = capture ? capture : "";
  header_print("P35ENGINE", "INIT mode=passthrough layer_backend=mixed_array weights=Q4NX prefill=P0");
}

inline npu_app& layer(int type, int context, int max_l) {
  ::iron::require(type >= 0 && type < 4, "P35 unknown layer type");
  auto& op = S().layers[type];
  const std::vector<int32_t> params{int32_t(context), int32_t(max_l)};
  if (params != op.params) {
    auto words = sequence_for_engine_type<Sequences>(type, context, max_l);
    ::iron::require(words.has_value(), "P35 dynamic sequence generation failed");
    op.app.seq()->from_vector(*words);
    op.params = params;
  }
  return op.app;
}

template <class... Buffers>
auto create_run(int type, int context, int max_l, Buffers&... args) {
  return observed("create_layer_run", [&]() {
    return layer(type, context, max_l).create_run(args...);
  });
}

template <class... Buffers>
ert_cmd_state run(int type, int context, int max_l, Buffers&... args) {
  return observed("immediate_layer", [&]() {
    const auto result = layer(type, context, max_l)(args...);
    ::iron::require(result == ERT_CMD_STATE_COMPLETED, "P35 immediate layer failed");
    return result;
  });
}

inline void dump(const std::string& name, bytes& buffer) {
  buffer.sync_from_device();
  std::ofstream file(S().capture + "/" + name, std::ios::binary | std::ios::trunc);
  ::iron::require(file.good() && bool(file.write(reinterpret_cast<const char*>(buffer.data()), buffer.size())),
                  "P35 cannot capture " + name);
}

inline void capture(int token, int context, int max_l, int type,
                    bytes& x, bytes& proj, bytes& rms, bytes& rr, bytes& kv) {
  if (S().captured || S().capture.empty()) return;
  ::iron::require(is_non_skip_swa(type), "P35 layer-0 capture requires non-skip SWA");
  std::filesystem::create_directories(S().capture);
  dump("x.u16", x); dump("proj.bin", proj); dump("rms.u16", rms);
  dump("rope_rms.u16", rr); dump("kv.u16", kv);
  std::ofstream metadata(S().capture + "/metadata.json");
  ::iron::require(metadata.good(), "P35 capture metadata");
  metadata << "{\"mode\":\"passthrough\",\"layer_type\":\"swa\",\"layer_index\":0,\"context_len\":"
           << context << ",\"max_l\":" << max_l << ",\"token_id\":" << token << "}\n";
  S().captured = true;
  header_print("P35ENGINE", "CAPTURE stage=decode_after_embedding_before_layers context=" + std::to_string(context));
}

inline void complete(int context, bool preemption) {
  ++S().completed;
  header_print("P35ENGINE", "DECODE_DONE mode=passthrough path=" + std::string(preemption ? "immediate" : "runlist") +
               " context=" + std::to_string(context) + " count=" + std::to_string(S().completed) + " state=4");
}
}  // namespace p35engine

#undef FLM_OV_engine_init
#define FLM_OV_engine_init(expr, npu, config) ([&]() { \
  static_assert(int(e_gemma4e_swa_layer) == 0 && int(e_gemma4e_global_layer) == 1 && \
                int(e_gemma4e_swa_layer_skip) == 2 && int(e_gemma4e_global_layer_skip) == 3, \
                "P35 adapter must match the engine's layer-type bit masks"); \
  ::p35engine::init(npu, config); }())

#define FLM_HAS_OVERRIDE_global_layer_run FLM_PP_PROBE()
#define FLM_HAS_OVERRIDE_swa_layer_run FLM_PP_PROBE()
#define FLM_HAS_OVERRIDE_global_skip_layer_run FLM_PP_PROBE()
#define FLM_HAS_OVERRIDE_swa_skip_layer_run FLM_PP_PROBE()
#define P35_ARGS(i, kv) this->x, this->proj_weights[i], this->rms_weights[i], this->rope_rms_weights[i], kv
#define FLM_OV_global_layer_run(expr, type, i, L, max_l) ::p35engine::create_run(int(type), L, max_l, P35_ARGS(i, this->kv_caches[i]))
#define FLM_OV_swa_layer_run FLM_OV_global_layer_run
#define FLM_OV_global_skip_layer_run(expr, type, i, L, max_l) ::p35engine::create_run(int(type), L, max_l, P35_ARGS(i, this->kv_caches[last_global_kv_cache_layer_idx]))
#define FLM_OV_swa_skip_layer_run(expr, type, i, L, max_l) ::p35engine::create_run(int(type), L, max_l, P35_ARGS(i, this->kv_caches[last_swa_kv_cache_layer_idx]))

#define FLM_HAS_OVERRIDE_global_layer FLM_PP_PROBE()
#define FLM_HAS_OVERRIDE_swa_layer FLM_PP_PROBE()
#define FLM_HAS_OVERRIDE_global_skip_layer FLM_PP_PROBE()
#define FLM_HAS_OVERRIDE_swa_skip_layer FLM_PP_PROBE()
#define FLM_OV_global_layer(expr, type, i, L, max_l) ::p35engine::run(int(type), L, max_l, P35_ARGS(i, this->kv_caches[i]))
#define FLM_OV_swa_layer FLM_OV_global_layer
#define FLM_OV_global_skip_layer(expr, type, i, L, max_l) ::p35engine::run(int(type), L, max_l, P35_ARGS(i, this->kv_caches[last_global_kv_cache_layer_idx]))
#define FLM_OV_swa_skip_layer(expr, type, i, L, max_l) ::p35engine::run(int(type), L, max_l, P35_ARGS(i, this->kv_caches[last_swa_kv_cache_layer_idx]))

#define FLM_HAS_OVERRIDE_global_layer_mv FLM_PP_PROBE()
#define FLM_HAS_OVERRIDE_swa_layer_mv FLM_PP_PROBE()
#define FLM_HAS_OVERRIDE_global_skip_layer_mv FLM_PP_PROBE()
#define FLM_HAS_OVERRIDE_swa_skip_layer_mv FLM_PP_PROBE()
#define FLM_OV_global_layer_mv(expr, type, i) FLM_OV_global_layer(expr, type, i, this->current_context_length, this->MAX_L)
#define FLM_OV_swa_layer_mv FLM_OV_global_layer_mv
#define FLM_OV_global_skip_layer_mv(expr, type, i) FLM_OV_global_skip_layer(expr, type, i, this->current_context_length, this->MAX_L)
#define FLM_OV_swa_skip_layer_mv(expr, type, i) FLM_OV_swa_skip_layer(expr, type, i, this->current_context_length, this->MAX_L)

#define FLM_HAS_OVERRIDE_p35_decode_begin FLM_PP_PROBE()
#define FLM_HAS_OVERRIDE_p35_decode_complete FLM_PP_PROBE()
#define FLM_OV_p35_decode_begin(expr, token) ::p35engine::observed("decode_capture", [&]() { ::p35engine::capture(token, this->current_context_length, this->MAX_L, int(this->layer_types[0]), this->x, this->proj_weights[0], this->rms_weights[0], this->rope_rms_weights[0], this->kv_caches[0]); })
#define FLM_OV_p35_decode_complete(expr, context, preemption) ::p35engine::complete(context, preemption)
