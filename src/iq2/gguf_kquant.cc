// Runtime GGUF record: uint32 type + 176 original bytes (zero padding).
// IQ2 codebooks/decoder are prepended from the audited source snapshot.
#include <stdint.h>
#include <string.h>
static float gg_half(const uint8_t* p) {
  unsigned h=unsigned(p[0])|(unsigned(p[1])<<8),e=(h>>10)&31,m=h&1023;
  uint32_t bits=(h&0x8000)<<16;
  if(e==31) bits|=0x7f800000u|(m<<13);
  else if(e) bits|=((e+112)<<23)|(m<<13);
  else if(m) {int power=-14;while(!(m&1024)){m<<=1;--power;}bits|=uint32_t(power+127)<<23;bits|=(m&1023)<<13;}
  float value;memcpy(&value,&bits,4);return value;
}
static uint16_t gg_bf(float value) {
  uint32_t bits;memcpy(&bits,&value,4);
  return uint16_t((bits+0x7fff+((bits>>16)&1))>>16);
}
static void gg_qk_scalar(const uint8_t* p,uint16_t* out,unsigned type);
#if IQ2_VECTOR_AIE
// half(p)*k as IEEE fp32 using integer ops. The product has at most 17
// significant bits, so it is exact, equal to GGML's float multiply.
static float gg_half_times(const uint8_t* p,unsigned k) {
  const unsigned h=unsigned(p[0])|(unsigned(p[1])<<8),e=(h>>10)&31,m=h&1023;
  if(e==31)return gg_half(p)*float(k);
  const uint32_t mant=e?(m|1024):m,prod=mant*k;const int power=e?int(e)-25:-24;
  uint32_t bits=(h&0x8000)<<16;
  if(prod){const unsigned msb=31-__builtin_clz(prod);
    bits|=(uint32_t(power+int(msb)+127)<<23)|((prod<<(23-msb))&0x7fffff);}
  float value;memcpy(&value,&bits,4);return value;
}
// Vector K-quant decode. q*factor is exact in FP32 (<=22 bits); one FP32
// subtraction and one RNE conversion to BF16 then match GGML's float path.
static void gg_store(uint16_t* out,const aie::vector<uint8_t,32>& q,
                     const aie::vector<float,32>& factor,const aie::vector<float,32>& offset) {
  const aie::vector<float,32> qf=aie::to_float<float>(aie::unpack(q).template cast_to<int16_t>());
  const aie::vector<float,32> product=aie::mul(qf,factor).template to_vector<float>();
  aie::accum<accfloat,32> acc;acc.from_vector(aie::sub(product,offset));
  aie::store_v(reinterpret_cast<bfloat16*>(out),acc.template to_vector<bfloat16>());
}
static void gg_qk(const uint8_t* p,uint16_t* out,unsigned type) {
  const auto saved=aie::swap_rounding(aie::rounding_mode::conv_even);
  // Shift by 16 bytes so every qs/qh run starts 32-byte aligned.
  alignas(32) uint8_t rec[16+176];
  const unsigned bytes=type==10?84:type==12?144:176;
  for(unsigned i=0;i<bytes;++i)rec[16+i]=p[i];
  const uint8_t* r=rec+16;
  if(type==10) {
    for(unsigned n=0;n<2;++n)for(unsigned j=0;j<4;++j) {
      const unsigned g=n*8+j*2,sa=r[g],sb=r[g+1];
      const auto factor=aie::concat(aie::broadcast<float,16>(gg_half_times(r+80,sa&15)),
                                    aie::broadcast<float,16>(gg_half_times(r+80,sb&15)));
      const auto offset=aie::concat(aie::broadcast<float,16>(gg_half_times(r+82,sa>>4)),
                                    aie::broadcast<float,16>(gg_half_times(r+82,sb>>4)));
      const aie::vector<uint8_t,32> raw=aie::load_v<32>(r+16+n*32);
      gg_store(out+g*16,aie::bit_and(aie::downshift(raw,2*j),aie::broadcast<uint8_t,32>(3)),factor,offset);
    }
  } else {
    const uint8_t* s=r+4;
    const aie::vector<uint8_t,32> qh=aie::load_v<32>(r+16);
    for(unsigned group=0;group<8;++group) {
      const unsigned sc=group<4?s[group]&63:(s[group+4]&15)|((s[group-4]>>6)<<4);
      const unsigned mn=group<4?s[group+4]&63:(s[group+4]>>4)|((s[group]>>6)<<4);
      const aie::vector<uint8_t,32> raw=aie::load_v<32>(r+(type==13?48:16)+(group/2)*32);
      aie::vector<uint8_t,32> q=group%2?aie::downshift(raw,4):aie::bit_and(raw,aie::broadcast<uint8_t,32>(15));
      if(type==13){
        const auto high=aie::neq(aie::bit_and(qh,aie::broadcast<uint8_t,32>(uint8_t(1u<<group))),aie::zeros<uint8_t,32>());
        q=aie::add(q,aie::select(uint8_t(0),uint8_t(16),high));
      }
      gg_store(out+group*32,q,aie::broadcast<float,32>(gg_half_times(r,sc)),
               aie::broadcast<float,32>(gg_half_times(r+2,mn)));
    }
  }
  aie::set_rounding(saved);
}
#else
static void gg_qk(const uint8_t* p,uint16_t* out,unsigned type){gg_qk_scalar(p,out,type);}
#endif
static void gg_qk_scalar(const uint8_t* p,uint16_t* out,unsigned type) {
  if(type==10) {
    const float d=gg_half(p+80),m=gg_half(p+82);
    for(unsigned n=0;n<2;++n)for(unsigned j=0;j<4;++j)for(unsigned half=0;half<2;++half) {
      unsigned group=n*8+j*2+half,sc=p[group];
      const float factor=d*(sc&15),offset=m*(sc>>4);
      for(unsigned lane=0;lane<16;++lane) {
        const unsigned q=(p[16+n*32+half*16+lane]>>(j*2))&3;
        volatile float product=factor*q;
        out[group*16+lane]=gg_bf(product-offset);
      }
    }
  } else {
    const float d=gg_half(p),m=gg_half(p+2);const auto* s=p+4;
    for(unsigned group=0;group<8;++group) {
      const unsigned sc=group<4?s[group]&63:(s[group+4]&15)|((s[group-4]>>6)<<4);
      const unsigned mn=group<4?s[group+4]&63:(s[group+4]>>4)|((s[group]>>6)<<4);
      const float factor=d*sc,offset=m*mn;
      for(unsigned lane=0;lane<32;++lane) {
        const unsigned qbyte=p[(type==13?48:16)+(group/2)*32+lane];
        const unsigned q=((qbyte>>(4*(group%2)))&15)+((type==13 && (p[16+lane]&(1<<group)))?16:0);
        volatile float product=factor*q;
        out[group*32+lane]=gg_bf(product-offset);
      }
    }
  }
}
extern "C" void gguf_decode(const uint8_t* input,uint16_t* output) {
  // Four consecutive records belong to one format. IQ2 keeps its proven
  // vectorized decoder; the small gather preserves original GGUF bytes.
  if(input[0]==16 && input[180]==16 && input[360]==16 && input[540]==16) {
    alignas(32) uint8_t compact[264];
    for(unsigned b=0;b<4;++b)for(unsigned j=0;j<66;++j)compact[b*66+j]=input[b*180+4+j];
    iq2_decode(compact,output);return;
  }
  for(unsigned b=0;b<4;++b) {
    const auto* p=input+b*180;
    if(p[0]==10 || p[0]==12 || p[0]==13)gg_qk(p+4,output+b*256,p[0]);
    else for(unsigned j=0;j<256;++j)output[b*256+j]=0x7fc0;
  }
}
