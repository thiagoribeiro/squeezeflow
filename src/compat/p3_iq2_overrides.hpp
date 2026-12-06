#pragma once

// Preserve the audited, working SDK prefill overrides. Only layer-0 Q gains
// an IQ2 path. All other prefill projections and the decode runlist stay Q4NX.
#include "overrides.hpp"
#include "p3_iq2_package.hpp"

#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace p3iq2 {
struct State {
  std::string mode, capture;
  npu_app_manager* manager = nullptr;
  buffer<uint8_t> packed, reference;
  buffer<uint16_t> expected;
  bool captured = false;
  size_t calls = 0;
};
inline std::unique_ptr<State>& storage() {
  static auto instance = std::make_unique<State>();
  return instance;
}
inline State& S() { return *storage(); }

template <class Npu, class Config>
void engine_init(Npu* npu, const Config& config) {
  storage() = std::make_unique<State>();
  ::iron::engine_init(npu, config);
  const char* mode = std::getenv("FLM_P3_IQ2_MODE");
  S().mode = mode ? mode : "compare";
  require(S().mode == "native" || S().mode == "control" || S().mode == "compare", "unknown mode");
  const char* capture = std::getenv("FLM_P3_IQ2_CAPTURE_DIR");
  S().capture = capture ? capture : "";
  const auto root = ::iron::S().dir + "/p3_iq2/";
  auto package = load_package(root + "package.bin");
  if (S().mode != "control") {
    S().manager = npu->register_xclbin(utils::path_join(config.exec_path, "xclbins", config.model_name, "iq2_prefill.xclbin"));
    S().packed = S().manager->template create_bo_buffer<uint8_t>(package.payload.size());
    std::memcpy(S().packed.data(), package.payload.data(), package.payload.size());
    S().packed.sync_to_device();
  }
  if (S().mode != "native") {
    auto bfp = read_file(root + "reference.bfp.bin", Package::bfp_bytes);
    require(fnv64(bfp.data(), bfp.size()) == package.reference_checksum, "reference BFP checksum");
    S().reference = ::iron::S().mm->template create_bo_buffer<uint8_t>(bfp.size());
    std::memcpy(S().reference.data(), bfp.data(), bfp.size());
    S().reference.sync_to_device();
    if (S().mode == "compare")
      S().expected = ::iron::S().mm->template create_bo_buffer<uint16_t>(size_t(256) * 2048);
  }
  header_print("P3IQ2", "INIT mode=" + S().mode + " layer=0 tensor=model.layers.0.self_attn.q_proj.weight K=1536 N=2048 payload=811008 hybrid_prefill_only=1");
}

inline void dump(const std::string& path, const void* data, size_t bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  require(out.good() && bool(out.write(static_cast<const char*>(data), bytes)), "cannot write capture: " + path);
}

template <class Layer, class Shape, class Buffers>
ert_cmd_state q_proj(const Layer& weight, const Shape& shape, Buffers& buffers, bytes& qkv) {
  if (::iron::S().layer != 0) return ::iron::q_proj(weight, shape, buffers, qkv);
  require(shape.L_padded == 256 && weight.attn_q.shape[0] == 1536 && weight.attn_q.shape[1] == 2048,
          "layer-0 Q prototype requires M256/K1536/N2048; longer prompt chunks are not covered");
  auto& a = buffers->hidden_state_buffer;
  auto& c = buffers->q_buffer;
  require(a.size() >= size_t(256) * 1536 && c.size() >= size_t(256) * 2048, "activation/output BO too small");
  ert_cmd_state state = ERT_CMD_STATE_COMPLETED;
  if (S().mode == "control") {
    state = ::iron::gemm(256, 1536, 2048)(a, S().reference, c);
  } else {
    auto& app = ::iron::operator_for(S().manager, "p3_iq2/native.bin");
    state = app(a, S().packed, c);
    require(state == ERT_CMD_STATE_COMPLETED, "native IQ2 dispatch did not complete");
    if (S().mode == "compare") {
      const auto control = ::iron::gemm(256, 1536, 2048)(a, S().reference, S().expected);
      require(control == ERT_CMD_STATE_COMPLETED, "reference dispatch did not complete");
      c.sync_from_device();
      S().expected.sync_from_device();
      if (!S().captured && !S().capture.empty()) {
        std::filesystem::create_directories(S().capture);
        a.sync_from_device();
        dump(S().capture + "/A.u16", a.data(), size_t(256) * 1536 * 2);
        dump(S().capture + "/Q-native.u16", c.data(), size_t(256) * 2048 * 2);
        dump(S().capture + "/Q-control.u16", S().expected.data(), size_t(256) * 2048 * 2);
        S().captured = true;
      }
      require(std::memcmp(c.data(), S().expected.data(), size_t(256) * 2048 * 2) == 0,
              "native IQ2 Q differs from the SDK with the same decoded IQ2 weights; inspect the captured A/Q buffers");
    }
  }
  require(state == ERT_CMD_STATE_COMPLETED, "Q projection did not complete");
  ++S().calls;
  header_print("P3IQ2", "Q_RETURN mode=" + S().mode + " layer=0 M=256 K=1536 N=2048 state=4 call=" + std::to_string(S().calls) +
               (S().mode == "compare" ? " compared_elements=524288 bit_mismatches=0" : ""));
  return state;
}
}  // namespace p3iq2

#undef FLM_OV_engine_init
#define FLM_OV_engine_init(expr, npu, config) ::p3iq2::engine_init(npu, config)
#undef FLM_OV_q_swa_proj
#define FLM_OV_q_swa_proj(expr, desc, type, shape) \
  ::p3iq2::q_proj((desc)->weight_desc(type), shape, bufs, qkv_weights)
