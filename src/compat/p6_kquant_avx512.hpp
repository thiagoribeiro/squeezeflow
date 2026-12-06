// P6: AVX-512 K-quant x FP32 dot products for the CPU route (one row).
// Same per-group formula as the scalar cpu_gemv: factor*sum(q*a) - offset*sum(a),
// with the sums vectorized (FP32 summation order differs; -ffast-math already
// allowed the compiler to reorder the scalar loop).
#pragma once
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include "p6_iq2_grid.hpp"
// The dot functions carry the same target as half_to_float (F16C) so that it is
// inlined: the engine is built without -mf16c, and an out-of-line call per group
// forces the AVX-512 accumulators to be spilled and reloaded.
#define KQ_TARGET __attribute__((target("avx512f,avx512vl,avx512bw,avx512dq,fma,f16c")))
namespace kqavx {
__attribute__((target("f16c"))) inline float half_to_float(const uint8_t* p){uint16_t h;std::memcpy(&h,p,2);return _cvtsh_ss(h);}
// Q5_K: 176-byte blocks. a: K floats; gs: K/16 partial sums of a (16-wide).
KQ_TARGET inline float dot_q5k(const uint8_t* row,size_t blocks,const float* a,const float* gs){
  __m512 acc=_mm512_setzero_ps();float offs=0;
  for(size_t kb=0;kb<blocks;++kb){
    const uint8_t* p=row+kb*176;const float* ab=a+kb*256;const float* g16=gs+kb*16;
    const float d=half_to_float(p),m=half_to_float(p+2);const uint8_t* sc6=p+4;const uint8_t* qh=p+16;const uint8_t* qs=p+48;
    const __m128i qh0=_mm_loadu_si128((const __m128i*)qh),qh1=_mm_loadu_si128((const __m128i*)(qh+16));
    for(int j=0;j<4;++j){
      const __m128i b0=_mm_loadu_si128((const __m128i*)(qs+j*32)),b1=_mm_loadu_si128((const __m128i*)(qs+j*32+16));
      for(int h=0;h<2;++h){
        const int g=2*j+h;
        const int sc=g<4?sc6[g]&63:(sc6[g+4]&15)|((sc6[g-4]>>6)<<4);
        const int mn=g<4?sc6[g+4]&63:(sc6[g+4]>>4)|((sc6[g]>>6)<<4);
        const __m128i bit=_mm_set1_epi8(char(1<<g));
        __m512 s=_mm512_setzero_ps();
        for(int half=0;half<2;++half){
          const __m128i b=half?b1:b0;
          __m512i q=_mm512_cvtepu8_epi32(b);
          q=h?_mm512_srli_epi32(q,4):_mm512_and_si512(q,_mm512_set1_epi32(15));
          const __mmask16 hm=_mm_test_epi8_mask(half?qh1:qh0,bit);
          q=_mm512_mask_or_epi32(q,hm,q,_mm512_set1_epi32(16));
          s=_mm512_fmadd_ps(_mm512_cvtepi32_ps(q),_mm512_loadu_ps(ab+g*32+half*16),s);
        }
        acc=_mm512_fmadd_ps(s,_mm512_set1_ps(d*float(sc)),acc);
        offs+=(m*float(mn))*(g16[2*g]+g16[2*g+1]);
      }
    }
  }
  return _mm512_reduce_add_ps(acc)-offs;
}
// Q4_K: 144-byte blocks.
KQ_TARGET inline float dot_q4k(const uint8_t* row,size_t blocks,const float* a,const float* gs){
  __m512 acc=_mm512_setzero_ps();float offs=0;
  for(size_t kb=0;kb<blocks;++kb){
    const uint8_t* p=row+kb*144;const float* ab=a+kb*256;const float* g16=gs+kb*16;
    const float d=half_to_float(p),m=half_to_float(p+2);const uint8_t* sc6=p+4;const uint8_t* qs=p+16;
    for(int j=0;j<4;++j)for(int h=0;h<2;++h){
      const int g=2*j+h;
      const int sc=g<4?sc6[g]&63:(sc6[g+4]&15)|((sc6[g-4]>>6)<<4);
      const int mn=g<4?sc6[g+4]&63:(sc6[g+4]>>4)|((sc6[g]>>6)<<4);
      __m512 s=_mm512_setzero_ps();
      for(int half=0;half<2;++half){
        __m512i q=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(qs+j*32+half*16)));
        q=h?_mm512_srli_epi32(q,4):_mm512_and_si512(q,_mm512_set1_epi32(15));
        s=_mm512_fmadd_ps(_mm512_cvtepi32_ps(q),_mm512_loadu_ps(ab+g*32+half*16),s);
      }
      acc=_mm512_fmadd_ps(s,_mm512_set1_ps(d*float(sc)),acc);
      offs+=(m*float(mn))*(g16[2*g]+g16[2*g+1]);
    }
  }
  return _mm512_reduce_add_ps(acc)-offs;
}
// Q2_K: 84-byte blocks.
KQ_TARGET inline float dot_q2k(const uint8_t* row,size_t blocks,const float* a,const float* gs){
  __m512 acc=_mm512_setzero_ps();float offs=0;
  for(size_t kb=0;kb<blocks;++kb){
    const uint8_t* p=row+kb*84;const float* ab=a+kb*256;const float* g16=gs+kb*16;
    const float d=half_to_float(p+80),m=half_to_float(p+82);
    for(int n2=0;n2<2;++n2)for(int half=0;half<2;++half){
      const __m512i v=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(p+16+n2*32+half*16)));
      for(int j=0;j<4;++j){
        const int group=n2*8+j*2+half,sc=p[group];
        const __m512i q=_mm512_and_si512(_mm512_srli_epi32(v,2*j),_mm512_set1_epi32(3));
        const __m512 s=_mm512_mul_ps(_mm512_cvtepi32_ps(q),_mm512_loadu_ps(ab+group*16));
        acc=_mm512_fmadd_ps(s,_mm512_set1_ps(d*float(sc&15)),acc);
        offs+=(m*float(sc>>4))*g16[group];
      }
    }
  }
  return _mm512_reduce_add_ps(acc)-offs;
}
// IQ2_XXS (66-byte blocks, consecutive blocks of the row `stride` bytes apart):
// sum over groups of db * sum(grid * sign * a), db = d * (0.5 + sub) / 4 (GGML).
KQ_TARGET inline float dot_iq2xxs(const uint8_t* row,size_t blocks,size_t stride,const float* a){
  __m512 acc=_mm512_setzero_ps();
  for(size_t kb=0;kb<blocks;++kb){
    const uint8_t* p=row+kb*stride;const float* ab=a+kb*256;const float d=half_to_float(p);
    for(int g=0;g<8;++g){
      uint32_t idx,meta;std::memcpy(&idx,p+2+g*8,4);std::memcpy(&meta,p+6+g*8,4);
      __m512 s=_mm512_setzero_ps();
      for(int pr=0;pr<2;++pr){
        const int l0=2*pr,l1=2*pr+1;
        const __m128i gb=_mm_set_epi64x((long long)IQ2XXS_GRID[(idx>>(8*l1))&255],(long long)IQ2XXS_GRID[(idx>>(8*l0))&255]);
        const __m512 v=_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(gb));
        const __mmask16 neg=__mmask16(IQ2_KSIGNS[(meta>>(7*l0))&127]|(IQ2_KSIGNS[(meta>>(7*l1))&127]<<8));
        s=_mm512_fmadd_ps(_mm512_mask_sub_ps(v,neg,_mm512_setzero_ps(),v),_mm512_loadu_ps(ab+g*32+pr*16),s);
      }
      acc=_mm512_fmadd_ps(s,_mm512_set1_ps(d*(0.5f+float(meta>>28))*0.25f),acc);
    }
  }
  return _mm512_reduce_add_ps(acc);
}
// R weight rows x M activation rows; same per-pair operation sequence as dot_iq2xxs.
template<int R,int M>
KQ_TARGET inline void dot_rm(const uint8_t* const* rows,size_t blocks,size_t stride,const float* a,size_t k,float* out,size_t ostride){
  __m512 acc[R][M];for(int w=0;w<R;++w)for(int r=0;r<M;++r)acc[w][r]=_mm512_setzero_ps();
  for(size_t kb=0;kb<blocks;++kb){
    for(int g=0;g<8;++g){
      __m512 v[R][2],db[R];
      for(int w=0;w<R;++w){
        const uint8_t* p=rows[w]+kb*stride;const float d=half_to_float(p);
        uint32_t idx,meta;std::memcpy(&idx,p+2+g*8,4);std::memcpy(&meta,p+6+g*8,4);
        for(int pr=0;pr<2;++pr){
          const int l0=2*pr,l1=2*pr+1;
          const __m128i gb=_mm_set_epi64x((long long)IQ2XXS_GRID[(idx>>(8*l1))&255],(long long)IQ2XXS_GRID[(idx>>(8*l0))&255]);
          const __m512 x=_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(gb));
          const __mmask16 neg=__mmask16(IQ2_KSIGNS[(meta>>(7*l0))&127]|(IQ2_KSIGNS[(meta>>(7*l1))&127]<<8));
          v[w][pr]=_mm512_mask_sub_ps(x,neg,_mm512_setzero_ps(),x);
        }
        db[w]=_mm512_set1_ps(d*(0.5f+float(meta>>28))*0.25f);
      }
      const float* ab=a+kb*256+g*32;
      for(int r=0;r<M;++r){
        const __m512 a0=_mm512_loadu_ps(ab+r*k),a1=_mm512_loadu_ps(ab+r*k+16);
        for(int w=0;w<R;++w){
          __m512 s=_mm512_fmadd_ps(v[w][0],a0,_mm512_setzero_ps());
          s=_mm512_fmadd_ps(v[w][1],a1,s);
          acc[w][r]=_mm512_fmadd_ps(s,db[w],acc[w][r]);
        }
      }
    }
  }
  for(int w=0;w<R;++w)for(int r=0;r<M;++r)out[w*ostride+r]=_mm512_reduce_add_ps(acc[w][r]);
}
// BF16 row (256-value blocks `stride` bytes apart) x FP32 activations.
KQ_TARGET inline float dot_bf16(const uint8_t* row,size_t blocks,size_t stride,const float* a){
  __m512 acc0=_mm512_setzero_ps(),acc1=_mm512_setzero_ps();
  for(size_t kb=0;kb<blocks;++kb){
    const uint16_t* w=reinterpret_cast<const uint16_t*>(row+kb*stride);const float* ab=a+kb*256;
    for(int i=0;i<256;i+=32){
      const __m512 w0=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w+i))),16));
      const __m512 w1=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w+i+16))),16));
      acc0=_mm512_fmadd_ps(w0,_mm512_loadu_ps(ab+i),acc0);acc1=_mm512_fmadd_ps(w1,_mm512_loadu_ps(ab+i+16),acc1);
    }
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(acc0,acc1));
}
}
