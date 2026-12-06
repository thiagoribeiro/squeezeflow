// Replay one captured layer independently, using the same HRX buffer path
// as the engine. Each replay runs in its own process with fresh input BOs.
#include <climits>
#include "gemma4e_npu_sequence.hpp"
#include "p35_control_swa.h"
#include "p35_layer_swa.h"
#include <filesystem>

namespace fs = std::filesystem;
using json = nlohmann::json;

static void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}
static json read_json(const fs::path& path) {
  std::ifstream file(path);
  require(file.good(), "Cannot read " + path.string());
  return json::parse(file);
}
static void save_json(const fs::path& path, const json& value) {
  std::ofstream file(path);
  require(file.good() && bool(file << value.dump(2) << '\n'), "Cannot write " + path.string());
}
static void write_bytes(const fs::path& path, const void* data, size_t size) {
  std::ofstream file(path, std::ios::binary);
  require(file.good() && bool(file.write(static_cast<const char*>(data), size)), "Cannot write " + path.string());
}

static void prepare(const fs::path& config_file, const fs::path& capture, const fs::path& out) {
  const auto metadata = read_json(capture / "metadata.json");
  require(metadata.at("layer_type") == "swa" && metadata.at("layer_index") == 0 &&
          metadata.at("mode") == "passthrough", "Expected captured Q4NX SWA layer zero");
  LM_Config config;
  const auto raw = read_json(config_file);
  // Only the text dimensions are needed; no model weights or frontend load.
  config._json_config = raw.contains("text_config") ? raw.at("text_config") : raw;
  gemma4e_desc d(config);
  require(d.D == 1536 && d.SWA_DH == 256 && d.INTERMEDIATE_SIZE == 6144,
          "Diagnostic requires the audited Gemma E2B geometry");
  gemma4e_seq_gen_parameters_t parameters = {
    .D=d.D, .DH=d.DH, .DQ=d.DQ, .DK=d.DK, .DV=d.DV,
    .SWA_DH=d.SWA_DH, .SWA_DQ=d.SWA_DQ, .SWA_DK=d.SWA_DK, .SWA_DV=d.SWA_DV,
    .PLI_D=d.PLI_D, .INTERMEDIATE_SIZE=d.INTERMEDIATE_SIZE,
    .NUM_ATTENTION_HEADS=d.num_attention_heads, .NUM_KEY_VALUE_HEADS=d.num_kv_heads,
    .SLIDING_WINDOW_SIZE=d.SLIDING_LENGTH, .VOCAB_SIZE_PADDED=d.vocab_size_padded,
    .enable_double_wide_mlp=d.enable_double_wide_mlp
  };
  const int context = metadata.at("context_len"), max_l = metadata.at("max_l");
  require(context >= 0 && context < max_l, "Invalid captured context");
  gemma4e_npu_sequence generator(parameters, max_l);
  generator.set_desc(&d);
  npu_sequence sequence(device_npu2);
  // Original engine's set_context_length passes L+1 to this generator.
  generator.gen_layer_seq(&sequence, context + 1, e_gemma4e_swa_layer);
  auto [data, count] = sequence.dump();
  fs::create_directories(out);
  write_bytes(out / "vendor.bin", data, count * sizeof(uint32_t));
  const auto stock = iron::seq::p35_control_swa::generate_txn_main_sequence(context, max_l);
  const auto mixed = iron::seq::p35_layer_swa::generate_txn_main_sequence(context, max_l);
  require(stock.has_value() && mixed.has_value(), "Cannot generate IRON transactions");
  write_bytes(out / "stock.bin", stock->data(), stock->size() * sizeof(uint32_t));
  write_bytes(out / "mixed.bin", mixed->data(), mixed->size() * sizeof(uint32_t));
  save_json(out / "vendor-sequence.json", {{"context_len",context}, {"max_l",max_l},
    {"engine_sequence_L",context+1}, {"layer_type",0}, {"transaction_words",count}});
}

static void replay(const fs::path& image, const fs::path& instructions,
                   const fs::path& capture, const fs::path& out) {
  hrx::device device(0);
  npu_xclbin_manager manager(device_npu2, &device);
  auto app = manager.register_xclbin(image.string())->create_app();
  const auto nbytes = fs::file_size(instructions);
  require(nbytes > 0 && nbytes % 4 == 0, "Invalid transaction size");
  std::vector<uint32_t> words(nbytes / 4);
  std::ifstream inst(instructions, std::ios::binary);
  require(bool(inst.read(reinterpret_cast<char*>(words.data()), nbytes)), "Cannot read transaction");
  app.seq()->from_vector(words);
  const std::array<std::string,5> names{"x.u16","proj.bin","rms.u16","rope_rms.u16","kv.u16"};
  std::vector<buffer<uint8_t>> buffers;
  buffers.reserve(names.size());
  for (const auto& name : names) {
    const auto path = capture / name;
    const size_t size = fs::file_size(path);
    require(size > 0, "Empty captured buffer");
    buffers.push_back(manager.create_bo_buffer<uint8_t>(size));
    std::ifstream file(path, std::ios::binary);
    require(bool(file.read(reinterpret_cast<char*>(buffers.back().data()), size)), "Cannot read " + name);
    buffers.back().sync_to_device();
  }
  const auto state = app(buffers[0], buffers[1], buffers[2], buffers[3], buffers[4]);
  require(state == ERT_CMD_STATE_COMPLETED, "Layer did not complete");
  fs::create_directories(out);
  for (int index : {0,4}) {
    buffers[index].sync_from_device();
    write_bytes(out / names[index], buffers[index].data(), buffers[index].size());
  }
  save_json(out / "dispatch.json", {{"state",int(state)}, {"hardware_dispatch",true},
    {"image",image.string()}, {"instructions",instructions.string()}});
}

int main(int argc, char** argv) {
  try {
    if (argc == 5 && std::string(argv[1]) == "prepare") prepare(argv[2],argv[3],argv[4]);
    else if (argc == 6 && std::string(argv[1]) == "run") replay(argv[2],argv[3],argv[4],argv[5]);
    else throw std::runtime_error("Usage: prepare CONFIG CAPTURE OUT | run IMAGE TXN CAPTURE OUT");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "P35 diagnostic: " << error.what() << '\n';
    return 1;
  }
}
