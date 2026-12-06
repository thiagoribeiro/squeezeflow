#pragma once

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace p3iq2 {
inline void require(bool ok, const std::string& text) {
  if (!ok) throw std::runtime_error("P3 IQ2 prefill: " + text);
}
inline uint64_t fnv64(const uint8_t* data, size_t size) {
  uint64_t value = UINT64_C(14695981039346656037);
  for (size_t i = 0; i < size; ++i) value = (value ^ data[i]) * UINT64_C(1099511628211);
  return value;
}
inline std::vector<uint8_t> read_file(const std::string& path, size_t expected) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  require(in.good() && in.tellg() == static_cast<std::streamoff>(expected), "wrong file size: " + path);
  std::vector<uint8_t> data(expected);
  in.seekg(0);
  require(bool(in.read(reinterpret_cast<char*>(data.data()), expected)), "short read: " + path);
  return data;
}
inline uint64_t little(const std::vector<uint8_t>& data, size_t offset, size_t count) {
  uint64_t value = 0;
  for (size_t i = 0; i < count; ++i) value |= uint64_t(data.at(offset + i)) << (8 * i);
  return value;
}
struct Package {
  static constexpr size_t header_bytes = 136;
  static constexpr size_t payload_bytes = 2048 * 6 * 66;
  static constexpr size_t bfp_bytes = size_t(1536) * 2048 * 9 / 8;
  std::vector<uint8_t> payload;
  uint64_t reference_checksum;
};
inline Package load_package(const std::string& path) {
  auto data = read_file(path, Package::header_bytes + Package::payload_bytes);
  const uint8_t magic[8] = {'F', 'L', 'M', 'I', 'Q', '2', 0, 1};
  for (size_t i = 0; i < 8; ++i) require(data[i] == magic[i], "package magic/version");
  const uint32_t fields[8] = {1, 0, 1536, 2048, 256, 16, 1, 1};
  for (size_t i = 0; i < 8; ++i)
    require(little(data, 8 + 4 * i, 4) == fields[i], "unsupported target, layer, shape, dtype or layout");
  require(little(data, 40, 8) == Package::payload_bytes && little(data, 48, 8) == Package::bfp_bytes,
          "package payload dimensions");
  Package result;
  result.payload.assign(data.begin() + Package::header_bytes, data.end());
  require(fnv64(result.payload.data(), result.payload.size()) == little(data, 56, 8), "IQ2 checksum");
  result.reference_checksum = little(data, 64, 8);
  return result;
}
}  // namespace p3iq2
