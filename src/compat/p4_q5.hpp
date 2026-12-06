#pragma once
// Q5_K row decoder for host embedding lookups. Matrix projections stay on NPU.
#include "p4_compact_weights.hpp"
#include <array>
#include <bit>

namespace p4compact {
inline float half_float(const uint8_t* data) {
  uint16_t bits;std::memcpy(&bits,data,2);
  _Float16 value;std::memcpy(&value,&bits,2);
  return float(value);
}
inline void q5_block(const uint8_t* block,float* output) {
  const float d=half_float(block),minimum=half_float(block+2);
  const auto* scales=block+4;
  for(int group=0;group<8;++group) {
    const int scale=group<4 ? scales[group]&63 : (scales[group+4]&15)|((scales[group-4]>>6)<<4);
    const int min=group<4 ? scales[group+4]&63 : (scales[group+4]>>4)|((scales[group]>>6)<<4);
    const float factor=d*scale,offset=minimum*min;
    for(int lane=0;lane<32;++lane) {
      const int low=(block[48+(group/2)*32+lane]>>(4*(group%2)))&15;
      const int high=(block[16+lane]&(1<<group)) ? 16 : 0;
      // Preserve GGML's separate product/subtraction even under engine fast-math.
      volatile float product=factor*(low+high);
      output[group*32+lane]=product-offset;
    }
  }
}
inline void q5_f32(std::span<const uint8_t> raw,std::span<float> output) {
  require(!raw.empty() && raw.size()%176==0 && output.size()/256==raw.size()/176 && output.size()%256==0,"Invalid Q5_K row buffers");
  for(size_t b=0;b<raw.size()/176;++b) q5_block(raw.data()+b*176,output.data()+b*256);
}
inline void q5_bf16(std::span<const uint8_t> raw,std::span<uint16_t> output,float scale) {
  require(!raw.empty() && raw.size()%176==0 && output.size()/256==raw.size()/176 && output.size()%256==0,"Invalid Q5_K BF16 row buffers");
  std::array<float,256> tile{};
  for(size_t b=0;b<raw.size()/176;++b) {
    q5_block(raw.data()+b*176,tile.data());
    for(size_t j=0;j<256;++j) {
      const uint32_t bits=std::bit_cast<uint32_t>(tile[j]*scale);
      require((bits&0x7f800000u)!=0x7f800000u,"Nonfinite embedding value");
      output[b*256+j]=uint16_t((bits+0x7fffu+((bits>>16)&1))>>16);
    }
  }
}
} // namespace p4compact
