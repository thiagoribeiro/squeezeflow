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
static void gg_qk(const uint8_t* p,uint16_t* out,unsigned type) {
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
