#pragma once
// P4.1: whole-GGUF path plus single-token GEMV. Copy of p4_full_overrides.hpp
// (the approved control stays unchanged); additions are marked P4.1.
// Prompt rows keep NPU dequantization and BF16 matrix products; a single new
// token uses one GEMV dispatch per matrix over GGUF blocks packed once at load.
#include "overrides.hpp"
#include "p4_embedding.hpp"
#include "mmRuntimeSequence.hpp"
#include <chrono>
#include <map>
#include <future>
#include <condition_variable>
#include <mutex>
#include <thread>
#include "p6_kquant_avx512.hpp"
#include <sys/mman.h>
#include <unistd.h>
#include <cmath>
#include <functional>
#include <set>

namespace p4full {
using p4compact::require;
constexpr size_t batch=4096,max_k=12288,max_n=12288,max_m=512;
// P6: persistent worker thread (its OpenMP team is created once and reused).
struct Worker {
  std::mutex m;std::condition_variable cv;std::function<void()> job;bool has=false,done=true,stop=false;std::thread th;
  Worker():th([this]{for(;;){std::function<void()> f;{std::unique_lock<std::mutex> l(m);cv.wait(l,[this]{return has||stop;});
    if(stop && !has)return;f=std::move(job);has=false;}
    f();{std::lock_guard<std::mutex> l(m);done=true;}cv.notify_all();}}){}
  void run(std::function<void()> f){{std::lock_guard<std::mutex> l(m);job=std::move(f);has=true;done=false;}cv.notify_all();}
  void wait(){std::unique_lock<std::mutex> l(m);cv.wait(l,[this]{return done;});}
  bool busy(){std::lock_guard<std::mutex> l(m);return !done;}
  ~Worker(){{std::lock_guard<std::mutex> l(m);stop=true;}cv.notify_all();if(th.joinable())th.join();}
};
struct State {
  std::shared_ptr<p4compact::EmbeddingSource> source;
  npu_app decode,mm;
  buffer<uint8_t> input;
  buffer<uint16_t> decoded;
  buffer<bf16> weights,a,c;
  std::string assets;
  std::string diagnostic;
  int layer=0;
  size_t projections=0,decodes=0;
  std::set<int> formats;
  std::map<std::tuple<int,int,int,bool>,std::vector<uint32_t>> sequences;
  // P4.1 GEMV state: one image per GGML type, one instruction stream per shape.
  struct GemvKind {npu_app_manager* manager=nullptr;buffer<uint16_t> a,c;};
  struct GemvTensor {int kind=0;size_t k=0,n=0;buffer<uint8_t> packed;npu_app* app=nullptr;npu_app* app_m=nullptr;
                    size_t n_npu=0;npu_app* app_part=nullptr;npu_app* app_m_part=nullptr;
                    std::vector<const uint8_t*> cpu_rows;size_t cpu_stride=66;bool bo_full=true;
                    size_t p_npu=0;npu_app* app_m_p=nullptr;};  // prompt: NPU rows [0,p_npu), CPU the rest  // P6 hybrid: NPU rows [0,n_npu) in the BO, rows n_npu.. read from the GGUF mapping
  // P6 prompt GEMV: prompt_m activation rows per dispatch, per-kind image and buffers.
  std::map<int,GemvKind> prompt_kinds;size_t prompt_m=0;bool prompt_gemv=false;double t_prompt=0;size_t prompt_calls=0;
  // P6 hybrid: K/V (CPU) computed on a worker thread while the NPU runs Q.
  bool overlap=true;std::unique_ptr<Worker> kv_worker=std::make_unique<Worker>(),split_worker=std::make_unique<Worker>();bool kv_pending=false;std::string kv_k,kv_v;std::vector<bf16> kv_input,kv_out_k,kv_out_v;
  double t_kv_wait=0;size_t kv_hits=0;bool cpu_avx=true;
  // P6 default: decode GEMV rows on the CPU (NPU dispatch overhead dominates a
  // single token); the prompt GEMV stays on the NPU. FLM_P6_NPU_FRAC=1: NPU decode.
  double npu_frac=0.0,t_split_wait=0;int split_threads=8;size_t split_rows=0;
  // P6: BO holds every row (prompt GEMV on the NPU; CPU decode rows read the BO),
  // or only the NPU rows (CPU rows read in place from the GGUF mapping).
  bool bo_full=true;double prompt_npu_frac=0.375,t_cpum=0;
  std::map<int,GemvKind> gemv_kinds;
  std::map<std::tuple<int,size_t,size_t>,std::unique_ptr<npu_app>> gemv_apps;
  std::map<std::string,GemvTensor> gemv;
  size_t gemv_calls=0,packed_bytes=0;
  double t_gemv=0,t_matrix=0,t_head=0,t_dispatch=0,t_branch=0;
  bool skip_zero=false,cpu_kv=true,cpu_head=true;
  // P6: gate/up pairs packed as one 2N-row matrix: name -> (combined, row offset).
  std::map<std::string,std::pair<std::string,size_t>> alias;
  std::vector<bf16> stash,stash_input;std::string stash_name;
  double t_cpu=0,t_attn=0;
  std::chrono::steady_clock::time_point token_start=std::chrono::steady_clock::now();
};
using clock_type=std::chrono::steady_clock;
inline double ms_since(clock_type::time_point t){return std::chrono::duration<double,std::milli>(clock_type::now()-t).count();}
inline std::unique_ptr<State>& storage(){static auto value=std::make_unique<State>();return value;}
inline State& S(){return *storage();}
inline void projection_selftest();
template<class Npu> void load_gemv(Npu* npu);
inline void reset(){storage()=std::make_unique<State>();S().source=p4compact::embedding_source();}
inline std::vector<uint8_t> read_file(const std::string& path){
  std::ifstream file(path,std::ios::binary|std::ios::ate);require(file.good(),"Missing full-model asset");
  const auto size=file.tellg();require(size>0 && size<64*1024*1024,"Invalid full-model asset length");
  std::vector<uint8_t> out(size);file.seekg(0);require(bool(file.read(reinterpret_cast<char*>(out.data()),out.size())),"Truncated full-model asset");return out;
}
template<class Npu,class Encoder,class Config>
void initialize(Npu* npu,Encoder* encoder,const Config& config){
  require(encoder!=nullptr,"BF16 matrix engine unavailable");
  S().assets=utils::path_join(config.exec_path,"xclbins",config.model_name);
  auto* manager=npu->register_xclbin(S().assets+"/gguf_decode.xclbin");S().decode=manager->create_app();
  ::iron::load_sequence(S().decode,S().assets+"/gguf_decode.bin");
  S().input=manager->template create_bo_buffer<uint8_t>(batch*180);
  S().decoded=manager->template create_bo_buffer<uint16_t>(batch*256);
  // Use the SDK's higher precision BF16 path; retain exact basis checks.
  require(encoder->proj_high_precision!=nullptr,"High precision BF16 matrix engine unavailable");
  S().mm=encoder->proj_high_precision->create_app();
  S().weights=encoder->proj_high_precision->template create_bo_buffer<bf16>(max_k*max_n/8);
  S().a=encoder->proj_high_precision->template create_bo_buffer<bf16>(max_m*max_k);
  S().c=encoder->proj_high_precision->template create_bo_buffer<bf16>(max_m*max_n);
  const char* diagnostic=std::getenv("FLM_P4_FULL_DIAGNOSTIC");
  S().diagnostic=diagnostic?diagnostic:"";
  auto test=read_file(S().assets+"/decoder-selftest.input");auto expected=read_file(S().assets+"/decoder-selftest.expected");
  require(test.size()==batch*180 && expected.size()==batch*512,"Invalid decoder self-test assets");
  std::memcpy(S().input.data(),test.data(),test.size());S().input.sync_to_device();
  require(S().decode(S().input,S().decoded)==ERT_CMD_STATE_COMPLETED,"GGUF NPU decoder self-test dispatch failed");
  S().decoded.sync_from_device();require(std::memcmp(S().decoded.data(),expected.data(),expected.size())==0,"GGUF NPU decoder differs from GGML self-test");
  header_print("P4FULL","DECODER_SELFTEST_PASS formats=IQ2_XXS,Q2_K,Q4_K,Q5_K blocks=4096 state=4");
  projection_selftest();
  load_gemv(npu);
}
inline const uint8_t* packed_block(const std::string& name,size_t row,size_t kb);
inline size_t width(const p4compact::Tensor& t){
  require(t.row_count>0,"Expected GGUF matrix");
  if(t.type==30)return t.row_bytes/2;
  const size_t bytes=t.type==16?66:t.type==10?84:t.type==12?144:t.type==13?176:0;
  require(bytes!=0 && t.row_bytes%bytes==0,"Unsupported GGUF matrix format");return t.row_bytes/bytes*256;
}
inline void load_matrix(const std::string& name,const p4compact::Tensor& t,size_t first,size_t rows){
  const size_t k=width(t),blocks=rows*k/256;
  require(k%256==0 && rows%64==0 && first<=t.row_count && rows<=t.row_count-first && rows*k<=S().weights.size(),"GGUF matrix exceeds bounded scratch");
  auto* destination=reinterpret_cast<uint16_t*>(S().weights.data());
  auto place=[&](size_t block,const uint16_t* values){
    const size_t row=block/(k/256),kb=block%(k/256);
    const size_t offset=((row/64)*(k/256)*64+kb*64+row%64)*256;
    std::memcpy(destination+offset,values,512);
  };
  if(t.type==30){
    for(size_t b=0;b<blocks;++b){
      const size_t row=first+b/(k/256),kb=b%(k/256);const uint8_t* packed=packed_block(name,row,kb);
      place(b,reinterpret_cast<const uint16_t*>(packed?packed:t.bytes().data()+first*t.row_bytes+b*512));
    }
  }else{
    const size_t bytes=t.type==16?66:t.type==10?84:t.type==12?144:176;
    for(size_t offset=0;offset<blocks;offset+=batch){
      const size_t count=std::min(batch,blocks-offset);
      std::memset(S().input.data(),0,batch*180);
      for(size_t b=0;b<batch;++b)S().input.data()[b*180]=uint8_t(t.type);
      for(size_t b=0;b<count;++b){
        // P4.1: read packed GEMV blocks when present, so the mmap pages can be released.
        const size_t index=offset+b,row=first+index/(k/256),kb=index%(k/256);const uint8_t* packed=packed_block(name,row,kb);
        std::memcpy(S().input.data()+b*180+4,packed?packed:t.bytes().data()+first*t.row_bytes+index*bytes,bytes);
      }
      S().input.sync_to_device();
      require(S().decode(S().input,S().decoded)==ERT_CMD_STATE_COMPLETED,"GGUF dequantization failed");
      S().decoded.sync_from_device();++S().decodes;
      for(size_t b=0;b<count;++b)place(offset+b,S().decoded.data()+b*256);
    }
    if(S().formats.insert(t.type).second)header_print("P4FULL","FORMAT_DONE ggml_type="+std::to_string(t.type)+" state=4");
  }
  S().weights.sync_to_device();
}
inline void mm_sequence(int m,int k,int n,bool gelu){
  const auto key=std::make_tuple(m,k,n,gelu);auto found=S().sequences.find(key);
  if(found==S().sequences.end()){
    generate_mm_sequence<bf16,bf16>(*S().mm.seq(),m,k,n,128,256,64,8,8,8,
      4096,10,4,8,0,0,0,false,true,true,false,gelu?1:0,0,-10000.0,1000000.0,false,0);
    // npu_sequence stores the generated words; keep one app per shape through
    // regeneration rather than retaining a graph of weight buffers.
  } else S().mm.seq()->from_vector(found->second);
}
// ---- P4.1 single-token GEMV ----
inline size_t gemv_stride(int kind){return kind==16?66:kind==10?84:kind==12?144:kind==13?176:kind==30?512:0;}
inline bool has_gemv(const std::string& name){return S().gemv.count(name)!=0 || S().alias.count(name)!=0;}
inline const uint8_t* packed_block(const std::string& name,size_t row,size_t kb){
  const auto al=S().alias.find(name);
  if(al!=S().alias.end())return packed_block(al->second.first,row+al->second.second,kb);
  const auto found=S().gemv.find(name);if(found==S().gemv.end())return nullptr;
  const auto& g=found->second;const size_t s=gemv_stride(g.kind),blocks=g.k/256;
  if(!g.bo_full && row>=g.n_npu)return g.cpu_rows.at(row-g.n_npu)+kb*s;
  return g.packed.data()+((row/32)*blocks+kb)*32*s+(row%32)*s;
}
// Drop this process's pages of a tensor range (read-only private file mapping;
// the data stays in the GGUF file and page cache).
inline size_t release_range(const uint8_t* data,size_t bytes){
  const size_t page=size_t(sysconf(_SC_PAGESIZE));
  const auto begin=reinterpret_cast<uintptr_t>(data),end=begin+bytes;
  const uintptr_t first=(begin+page-1)/page*page,last=end/page*page;
  if(last<=first)return 0;
  require(madvise(reinterpret_cast<void*>(first),last-first,MADV_DONTNEED)==0,"madvise failed");
  return last-first;
}
inline size_t release_pages(const p4compact::Tensor& t){
  const size_t page=size_t(sysconf(_SC_PAGESIZE));
  const auto begin=reinterpret_cast<uintptr_t>(t.bytes().data()),end=begin+t.bytes().size();
  const uintptr_t first=(begin+page-1)/page*page,last=end/page*page;
  if(last<=first)return 0;
  require(madvise(reinterpret_cast<void*>(first),last-first,MADV_DONTNEED)==0,"madvise failed");
  return last-first;
}
// out[N] = W[N,K] @ a[K] in BF16 (FP32 64-lane partials), weights decoded in the NPU core.
// P6 hybrid: IQ2_XXS rows [first,last) on the CPU, read from the packed GEMV
// buffer ([N/32][K/256][32][66]), FP32 dot with the GGML block formula.
inline void cpu_rows_iq2(State::GemvTensor& g,const bf16* a_bf,bf16* out,size_t first,size_t last){
  const size_t blocks=g.k/256;std::vector<float> a(g.k);for(size_t i=0;i<g.k;++i)a[i]=float(a_bf[i]);
  if(g.kind==30){  // BF16 (per_layer_model_proj)
    #pragma omp parallel for schedule(static) num_threads(S().split_threads)
    for(size_t row=first;row<last;++row)out[row]=bf16(kqavx::dot_bf16(g.cpu_rows[row-g.n_npu],blocks,g.cpu_stride,a.data()));
    return;
  }
  #pragma omp parallel for schedule(static) num_threads(S().split_threads)
  for(size_t row=first;row<last;++row)
    out[row]=bf16(kqavx::dot_iq2xxs(g.cpu_rows[row-g.n_npu],blocks,g.cpu_stride,a.data()));
}
inline const uint8_t* cpu_row(const State::GemvTensor& g,size_t row){
  if(g.bo_full)return g.packed.data()+(row/32)*(g.k/256)*32*66+(row%32)*66;
  return g.cpu_rows.at(row-g.n_npu);
}
// Prompt rows: a [count][k] -> out [count][n], weight rows [first, n). Two weight
// rows x eight activation rows per step; each value has the bits of dot_iq2xxs.
inline void cpu_rows_iq2_m(State::GemvTensor& g,const bf16* a_bf,size_t count,bf16* out,size_t first){
  const auto t0=clock_type::now();
  const size_t blocks=g.k/256,chunks=(count+7)/8;std::vector<float> a(chunks*8*g.k,0.0f);
  for(size_t i=0;i<count*g.k;++i)a[i]=float(a_bf[i]);
  require((g.n-first)%2==0,"Prompt CPU rows must be even");
  #pragma omp parallel for schedule(static) num_threads(S().split_threads)
  for(size_t row=first;row<g.n;row+=2){
    const uint8_t* rows[2]={cpu_row(g,row),cpu_row(g,row+1)};
    for(size_t c=0;c<chunks;++c){
      float o[2*8];kqavx::dot_rm<2,8>(rows,blocks,g.cpu_stride,a.data()+c*8*g.k,g.k,o,8);
      for(size_t r=c*8;r<std::min(count,c*8+8);++r){out[r*g.n+row]=bf16(o[r-c*8]);out[r*g.n+row+1]=bf16(o[8+r-c*8]);}
    }
  }
  S().t_cpum+=ms_since(t0);
}
inline void set_prompt_split(State::GemvTensor& g,const std::map<std::tuple<int,size_t,size_t>,npu_app*>& prompt_apps){
  g.p_npu=g.n;g.app_m_p=nullptr;
  if(g.kind!=16 || !g.bo_full || !S().prompt_gemv || S().prompt_npu_frac>=1.0)return;
  const size_t want=size_t(double(g.n)*S().prompt_npu_frac)/256*256;
  if(want==0){g.p_npu=0;return;}
  const auto found=prompt_apps.find({16,g.k,want});
  if(found!=prompt_apps.end() && want<g.n){g.p_npu=want;g.app_m_p=found->second;}
}
inline void set_split(State::GemvTensor& g){
  g.n_npu=g.n;g.app_part=nullptr;
  if(g.kind==30 && S().npu_frac<1.0){g.n_npu=0;return;}  // BF16 decode rows on the CPU
  if(g.kind!=16 || S().npu_frac>=1.0)return;
  const size_t want=size_t(double(g.n)*S().npu_frac)/256*256;
  if(want==0){g.n_npu=0;return;}
  const auto found=S().gemv_apps.find({16,g.k,want});
  if(found!=S().gemv_apps.end() && want<g.n){g.n_npu=want;g.app_part=found->second.get();}
}
inline void gemv(const std::string& name,const bf16* a,bf16* out){
  const auto start=clock_type::now();
  auto& g=S().gemv.at(name);auto& kd=S().gemv_kinds.at(g.kind);const size_t blocks=g.k/256;
  const bool cpu_part=g.n_npu<g.n;
  if(cpu_part){
    S().split_rows+=g.n-g.n_npu;
    if(g.n_npu==0){  // whole matrix on the CPU: run here, one OpenMP team for all CPU work
      const auto w=clock_type::now();cpu_rows_iq2(g,a,out,0,g.n);S().t_split_wait+=ms_since(w);++S().gemv_calls;S().t_gemv+=ms_since(start);return;
    }
    S().split_worker->run([&g,a,out]{cpu_rows_iq2(g,a,out,g.n_npu,g.n);});
  }
  npu_app* app=g.n_npu<g.n?g.app_part:g.app;const size_t n_out=g.n_npu<g.n?g.n_npu:g.n;
  auto* words=kd.a.data();
  for(size_t kb=0;kb<blocks;++kb){
    std::memcpy(words+kb*272,a+kb*256,512);std::memset(words+kb*272+256,0,32);
    words[kb*272+256]=kb==0;words[kb*272+257]=kb+1==blocks;
  }
  kd.a.sync_to_device();
  const auto dispatch_start=clock_type::now();
  const auto state=(*app)(kd.a,g.packed,kd.c);S().t_dispatch+=ms_since(dispatch_start);
  require(state==ERT_CMD_STATE_COMPLETED,("GGUF GEMV dispatch failed: "+name).c_str());
  kd.c.sync_from_device();
  const auto* c=kd.c.data();
  // [N/32][K/256][32] per-tile outputs; the last K block holds the final values.
  for(size_t group=0;group<n_out/32;++group)std::memcpy(out+group*32,c+(group*blocks+blocks-1)*32,64);
  if(cpu_part){const auto w=clock_type::now();S().split_worker->wait();S().t_split_wait+=ms_since(w);}
  ++S().gemv_calls;S().t_gemv+=ms_since(start);
}
// P6 prompt GEMV: rows [count][k] (count <= prompt_m) -> out [count][n].
// Same per-row accumulation as gemv(); unused activation rows are zero.
inline void gemv_m(const std::string& name,const bf16* a,size_t count,bf16* out){
  const auto start=clock_type::now();
  auto& g=S().gemv.at(name);auto& kd=S().prompt_kinds.at(g.kind);
  const size_t blocks=g.k/256,m=S().prompt_m,tile=m*256+16;
  require(g.app_m && count>=1 && count<=m,("Prompt GEMV unavailable: "+name).c_str());
  // NPU rows [0,npu_rows); the CPU computes the rest at the same time.
  size_t npu_rows=g.n;npu_app* app=g.app_m;
  if(!g.bo_full && g.n_npu<g.n){npu_rows=g.n_npu;app=g.app_m_part;}
  else if(g.p_npu<g.n){npu_rows=g.p_npu;app=g.app_m_p;}
  const bool cpu_part=npu_rows<g.n;const size_t n_out=npu_rows;
  if(cpu_part && npu_rows==0){cpu_rows_iq2_m(g,a,count,out,0);++S().prompt_calls;S().t_prompt+=ms_since(start);return;}
  if(cpu_part)S().split_worker->run([&g,a,count,out,npu_rows]{cpu_rows_iq2_m(g,a,count,out,npu_rows);});
  require(app!=nullptr,("Prompt GEMV part unavailable: "+name).c_str());
  auto* words=kd.a.data();
  for(size_t kb=0;kb<blocks;++kb){
    uint16_t* t=words+kb*tile;
    for(size_t r=0;r<m;++r){
      if(r<count)std::memcpy(t+r*256,a+r*g.k+kb*256,512);else std::memset(t+r*256,0,512);
    }
    std::memset(t+m*256,0,32);t[m*256]=kb==0;t[m*256+1]=kb+1==blocks;
  }
  kd.a.sync_to_device();
  const auto state=(*app)(kd.a,g.packed,kd.c);
  require(state==ERT_CMD_STATE_COMPLETED,("GGUF prompt GEMV dispatch failed: "+name).c_str());
  kd.c.sync_from_device();
  const auto* c=reinterpret_cast<const bf16*>(kd.c.data());
  // [N/32][K/256][32][m]; the last K block holds the final values.
  for(size_t group=0;group<n_out/32;++group){
    const bf16* src=c+((group*blocks+blocks-1)*32)*m;
    for(size_t j=0;j<32;++j)for(size_t r=0;r<count;++r)out[r*g.n+group*32+j]=src[j*m+r];
  }
  if(cpu_part)S().split_worker->wait();
  ++S().prompt_calls;S().t_prompt+=ms_since(start);
}
// CPU GEMV for the small per-layer K/V matrices (Q2_K, Q4_K), read in place
// from the GGUF mapping. Per group: factor*sum(q*a) - offset*sum(a) in FP32,
// as GGML's CPU dot does with factored scales. Keeping these two matrices
// off the NPU avoids two hardware-context switches per layer.
inline bool cpu_matrix(const std::string& name){
  if(name=="token_embd.weight")return S().cpu_head;
  if(!S().cpu_kv)return false;
  if(name.find(".attn_k.")!=std::string::npos || name.find(".attn_v.")!=std::string::npos)return true;
  // P6: the four Q2_K ffn_down matrices; the scalar K-quant AIE decode made them ~4 ms each.
  static std::map<std::string,bool> q2k;
  const auto found=q2k.find(name);if(found!=q2k.end())return found->second;
  const bool cpu=name.find(".ffn_down.")!=std::string::npos && int(S().source->weights.tensor(name).type)==10;
  q2k.emplace(name,cpu);return cpu;
}
inline void cpu_gemv(const std::string& name,const bf16* a_bf,bf16* out){
  const auto start=clock_type::now();
  const auto t=S().source->weights.tensor(name);const int kind=int(t.type);
  require(kind==10 || kind==12 || kind==13,"CPU GEMV supports Q2_K, Q4_K and Q5_K only");
  const size_t s=kind==10?84:kind==12?144:176,k=t.row_bytes/s*256,n=t.row_count,blocks=k/256;
  std::vector<float> a(k),sum16(k/16);
  for(size_t i=0;i<k;++i)a[i]=float(a_bf[i]);
  for(size_t g=0;g<k/16;++g){float v=0;for(size_t l=0;l<16;++l)v+=a[g*16+l];sum16[g]=v;}
  const uint8_t* base=t.bytes().data();const size_t row_bytes=t.row_bytes;
  const int threads=n>=8192?8:4;
  #pragma omp parallel for schedule(static) num_threads(threads)
  for(size_t row=0;row<n;++row){
    const uint8_t* r=base+row*row_bytes;float acc=0;
    if(S().cpu_avx){  // P6: AVX-512 dot (same formula, vector FP32 sums)
      out[row]=bf16(kind==13?kqavx::dot_q5k(r,blocks,a.data(),sum16.data()):kind==12?kqavx::dot_q4k(r,blocks,a.data(),sum16.data())
                    :kqavx::dot_q2k(r,blocks,a.data(),sum16.data()));
      continue;
    }
    for(size_t kb=0;kb<blocks;++kb){
      const uint8_t* p=r+kb*s;const float* ab=a.data()+kb*256;const float* gs=sum16.data()+kb*16;
      if(kind==10){
        const float d=p4compact::half_float(p+80),m=p4compact::half_float(p+82);
        for(int n2=0;n2<2;++n2)for(int j=0;j<4;++j)for(int half=0;half<2;++half){
          const int group=n2*8+j*2+half,sc=p[group];float dq=0;
          for(int l=0;l<16;++l)dq+=float((p[16+n2*32+half*16+l]>>(2*j))&3)*ab[group*16+l];
          acc+=(d*float(sc&15))*dq-(m*float(sc>>4))*gs[group];
        }
      }else{
        const float d=p4compact::half_float(p),m=p4compact::half_float(p+2);const uint8_t* sc6=p+4;
        const uint8_t* qs=p+(kind==13?48:16);const uint8_t* qh=p+16;
        for(int g=0;g<8;++g){
          const int sc=g<4?sc6[g]&63:(sc6[g+4]&15)|((sc6[g-4]>>6)<<4);
          const int mn=g<4?sc6[g+4]&63:(sc6[g+4]>>4)|((sc6[g]>>6)<<4);
          float dq=0;
          if(kind==13)for(int l=0;l<32;++l)dq+=float(((qs[(g/2)*32+l]>>(4*(g%2)))&15)|(((qh[l]>>g)&1)<<4))*ab[g*32+l];
          else for(int l=0;l<32;++l)dq+=float((qs[(g/2)*32+l]>>(4*(g%2)))&15)*ab[g*32+l];
          acc+=(d*float(sc))*dq-(m*float(mn))*(gs[2*g]+gs[2*g+1]);
        }
      }
    }
    out[row]=bf16(acc);
  }
  S().t_cpu+=ms_since(start);
}

// ---- P4.1 single-token attention on the CPU ----
// Same caches the NPU kernel reads (prefill-cache layout: K [MAX_L][DK], V at
// MAX_L*DK). FLM_P41_ATTN=npu keeps the SDK kernel; =check runs both and
// reports the difference for each CPU variant; default cpu.
namespace attn {
inline int mode(){static const int m=[]{const char* v=std::getenv("FLM_P41_ATTN");
  if(!v)return 1;std::string s(v);return s=="npu"?0:s=="check"?2:1;}();return m;}
inline float bfv(bf16 x){return float(x);}
// out[DQ] for one query row; window=0 means global; keys = positions [first, p].
inline void compute(float* out,const bf16* q,const bf16* cache,int max_l,int p,int heads,int kv_heads,int dh,
                    int dk,float scale,int first){
  const bf16* K=cache;const bf16* V=cache+size_t(max_l)*dk;const int n=p-first+1;
  std::vector<float> w(n);
  for(int h=0;h<heads;++h){
    const int kvh=h/(heads/kv_heads);const bf16* qh=q+size_t(h)*dh;float best=-INFINITY;
    for(int i=0;i<n;++i){const bf16* kr=K+size_t(first+i)*dk+size_t(kvh)*dh;float acc=0;
      for(int d=0;d<dh;++d)acc+=bfv(qh[d])*bfv(kr[d]);w[i]=acc*scale;best=std::max(best,w[i]);}
    float total=0;for(int i=0;i<n;++i){w[i]=std::exp(w[i]-best);total+=w[i];}
    float* o=out+size_t(h)*dh;for(int d=0;d<dh;++d)o[d]=0;
    for(int i=0;i<n;++i){const bf16* vr=V+size_t(first+i)*dk+size_t(kvh)*dh;const float c=w[i]/total;
      for(int d=0;d<dh;++d)o[d]+=c*bfv(vr[d]);}
  }
}
template<class Shape,class Desc>
bool run(buffer<bf16>& out,buffer<bf16>& q,buffer<bf16>& cache,const Shape& s,int max_l,Desc* desc,bool global,
         const std::function<void()>& npu){
  if(s.L_effective!=1 || mode()==0){npu();return false;}
  const int dh=global?desc->DH:desc->SWA_DH,dq=global?desc->DQ:desc->SWA_DQ,dk=global?desc->DK:desc->SWA_DK;
  const int heads=dq/dh,kv_heads=dk/dh,p=s.L_begin,window=global?0:int(desc->SLIDING_LENGTH);
  const bf16* qrow=q.data()+size_t(s.L_offset)*dq;
  std::vector<float> result(dq);
  if(mode()==2){
    npu();out.sync_from_device();const bf16* ref=out.data()+size_t(s.L_offset)*dq;
    static int reports=0;
    if(reports<12){++reports;
      std::string line=std::string(global?"global":"swa")+" p="+std::to_string(p);
      const float scales[2]={1.0f,1.0f/std::sqrt(float(dh))};
      for(int si=0;si<2;++si)for(int edge=0;edge<(global?1:2);++edge){
        const int first=global?0:std::max(0,p-window+1-edge);
        compute(result.data(),qrow,cache.data(),max_l,p,heads,kv_heads,dh,dk,scales[si],first);
        float worst=0,peak=0;
        for(int i=0;i<dq;++i){worst=std::max(worst,std::fabs(result[i]-float(ref[i])));peak=std::max(peak,std::fabs(float(ref[i])));}
        line+=" scale"+std::to_string(si)+"_edge"+std::to_string(edge)+"="+std::to_string(worst/std::max(peak,1e-20f));
      }
      header_print("P41","ATTN_CHECK "+line);
    }
    return false;
  }
  const auto start=clock_type::now();
  const int first=global?0:std::max(0,p-window+1);
  compute(result.data(),qrow,cache.data(),max_l,p,heads,kv_heads,dh,dk,1.0f,first);
  bf16* row=out.data()+size_t(s.L_offset)*dq;for(int i=0;i<dq;++i)row[i]=bf16(result[i]);
  out.sync_to_device();S().t_attn+=ms_since(start);
  return true;
}
}
inline float gelu_tanh(float x){return 0.5f*x*(1.0f+std::tanh(0.7978845608f*(x+0.044715f*x*x*x)));}
inline std::vector<uint8_t> read_file(const std::string& path);
// GEMV of one named matrix; a paired gate/up runs the combined matrix and
// returns its half. The up half of the last gate call is reused when the
// input row is identical (the MLP calls gate then up on the same input).
inline void gemv_named(const std::string& name,const bf16* a,bf16* out){
  const auto al=S().alias.find(name);
  if(al==S().alias.end()){gemv(name,a,out);return;}
  const auto& g=S().gemv.at(al->second.first);const size_t n=g.n/2;
  if(name==S().stash_name && S().stash_input.size()==g.k && std::memcmp(S().stash_input.data(),a,g.k*2)==0){
    std::memcpy(out,S().stash.data(),n*2);S().stash_name.clear();return;
  }
  std::vector<bf16> both(g.n);gemv(al->second.first,a,both.data());
  std::memcpy(out,both.data()+al->second.second,n*2);
  S().stash_name.clear();
  if(al->second.second==0){  // gate: keep the up half for the next call
    const auto up=std::string(name).replace(name.find(".ffn_gate."),10,".ffn_up.");
    S().stash.assign(both.begin()+n,both.end());S().stash_input.assign(a,a+g.k);S().stash_name=up;
  }
}
// Prompt rows through the prompt GEMV; gate/up pairs as in gemv_named.
inline void gemv_named_m(const std::string& name,const bf16* a,size_t count,bf16* out){
  const auto al=S().alias.find(name);
  if(al==S().alias.end()){gemv_m(name,a,count,out);return;}
  const auto& g=S().gemv.at(al->second.first);const size_t n=g.n/2;
  if(name==S().stash_name && S().stash_input.size()==count*g.k && std::memcmp(S().stash_input.data(),a,count*g.k*2)==0){
    std::memcpy(out,S().stash.data(),count*n*2);S().stash_name.clear();return;
  }
  std::vector<bf16> both(count*g.n);gemv_m(al->second.first,a,count,both.data());
  for(size_t r=0;r<count;++r)std::memcpy(out+r*n,both.data()+r*g.n+al->second.second,n*2);
  S().stash_name.clear();
  if(al->second.second==0){
    const auto up=std::string(name).replace(name.find(".ffn_gate."),10,".ffn_up.");
    S().stash.resize(count*n);
    for(size_t r=0;r<count;++r)std::memcpy(S().stash.data()+r*n,both.data()+r*g.n+n,n*2);
    S().stash_input.assign(a,a+count*g.k);S().stash_name=up;
  }
}
inline void gemv_selftest(){
  const auto bytes=read_file(S().assets+"/matrix-selftest.json");
  const auto cases=nlohmann::json::parse(bytes.begin(),bytes.end());size_t checked=0;
  for(const auto& entry:cases){
    const auto name=entry.at("tensor").get<std::string>();if(!has_gemv(name) && !cpu_matrix(name))continue;
    const size_t k=entry.at("K").get<size_t>(),n=entry.at("N").get<size_t>(),column=entry.at("second_column").get<size_t>();
    const auto tensor=S().source->weights.tensor(name);const size_t rows=tensor.row_count;
    require(width(tensor)==k && n<=rows,"GEMV self-test geometry differs");
    const auto expected=read_file(S().assets+"/"+entry.at("expected").get<std::string>());
    require(expected.size()==4*n,"Invalid GEMV basis fixture size");
    std::vector<bf16> a(k,bf16(0.0f)),out(rows);
    for(int which=0;which<2;++which){
      std::fill(a.begin(),a.end(),bf16(0.0f));a[which?column:17]=bf16(1.0f);
      if(cpu_matrix(name))cpu_gemv(name,a.data(),out.data());else gemv_named(name,a.data(),out.data());
      const auto* actual=reinterpret_cast<const uint16_t*>(out.data());
      for(size_t i=0;i<n;++i){
        uint16_t wanted;std::memcpy(&wanted,expected.data()+2*(which*n+i),2);
        const bool both_zero=((actual[i]|wanted)&0x7fff)==0;
        if(actual[i]!=wanted && !both_zero)
          throw std::runtime_error("GGUF GEMV basis self-test failed: "+name+" column="+std::to_string(which)+" row="+std::to_string(i)
                                   +" actual_bits="+std::to_string(actual[i])+" expected_bits="+std::to_string(wanted));
      }
    }
    header_print("P41",std::string(cpu_matrix(name)?"CPU":"GEMV")+"_BASIS_CASE_PASS tensor="+name);++checked;
  }
  require(checked>=10,"Too few GEMV self-test cases");
  header_print("P41","GEMV_SELFTEST_PASS cases="+std::to_string(checked));
}
template<class Npu> void load_gemv(Npu* npu){
  const auto start=clock_type::now();
  const auto bytes=read_file(S().assets+"/gemv.json");const auto spec=nlohmann::json::parse(bytes.begin(),bytes.end());
  // P6: padded rows outside the token are never read (logprobs bit-identical with and
  // without zeroing over 254 positions); FLM_P41_ZERO_PAD=1 restores the zero fill.
  S().skip_zero=std::getenv("FLM_P41_ZERO_PAD")==nullptr;
  S().cpu_kv=std::getenv("FLM_P41_NPU_KV")==nullptr;
  S().cpu_head=std::getenv("FLM_P41_NPU_HEAD")==nullptr;
  {const char* v=std::getenv("FLM_P6_OVERLAP");S().overlap=!(v && std::string(v)=="0");}
  {const char* v=std::getenv("FLM_P6_CPU_AVX");S().cpu_avx=!(v && std::string(v)=="0");}
  if(const char* v=std::getenv("FLM_P6_NPU_FRAC"))S().npu_frac=std::stod(v);
  if(const char* v=std::getenv("FLM_P6_CPU_THREADS"))S().split_threads=std::stoi(v);
  {const char* v=std::getenv("FLM_P6_BO_FULL");S().bo_full=!(v && std::string(v)=="0");}
  if(const char* v=std::getenv("FLM_P6_PROMPT_NPU_FRAC"))S().prompt_npu_frac=std::stod(v);
  // Register only the GEMV images some NPU tensor uses (16 xclbins per process).
  std::set<int> used;
  for(const auto& entry:spec.at("tensors"))if(!cpu_matrix(entry.at("name").get<std::string>()))used.insert(entry.at("kind").get<int>());
  if(spec.contains("pairs") && !spec.at("pairs").empty())used.insert(16);
  const char* prompt_env=std::getenv("FLM_P6_PROMPT_GEMV");
  S().prompt_gemv=spec.contains("prompt") && !(prompt_env && std::string(prompt_env)=="0") && S().cpu_kv && S().cpu_head;
  for(const auto& [key,file]:spec.at("images").items()){
    const int kind=std::stoi(key);if(!used.count(kind))continue;auto& kd=S().gemv_kinds[kind];
    kd.manager=npu->register_xclbin(S().assets+"/"+file.get<std::string>());
    kd.a=kd.manager->template create_bo_buffer<uint16_t>(spec.at("max_a_words").at(key).get<size_t>());
    kd.c=kd.manager->template create_bo_buffer<uint16_t>(spec.at("max_c_words").at(key).get<size_t>());
  }
  std::map<std::tuple<int,size_t,size_t>,npu_app*> prompt_apps;
  if(S().prompt_gemv){
    const auto& pr=spec.at("prompt");S().prompt_m=pr.at("M").get<size_t>();
    for(const auto& [key,file]:pr.at("images").items()){
      const int kind=std::stoi(key);if(!used.count(kind))continue;auto& kd=S().prompt_kinds[kind];
      kd.manager=npu->register_xclbin(S().assets+"/"+file.get<std::string>());
      kd.a=kd.manager->template create_bo_buffer<uint16_t>(pr.at("max_a_words").at(key).get<size_t>());
      kd.c=kd.manager->template create_bo_buffer<uint16_t>(pr.at("max_c_words").at(key).get<size_t>());
    }
    for(const auto& shape:pr.at("shapes")){
      const int kind=shape.at("kind");const size_t k=shape.at("K"),n=shape.at("N");
      if(!S().prompt_kinds.count(kind))continue;
      auto app=std::make_unique<npu_app>(S().prompt_kinds.at(kind).manager->create_app());
      ::iron::load_sequence(*app,S().assets+"/"+shape.at("insts").get<std::string>());
      prompt_apps[{kind,k,n}]=app.get();S().gemv_apps[{100+kind,k,n}]=std::move(app);
    }
  }
  for(const auto& shape:spec.at("shapes")){
    const int kind=shape.at("kind");const size_t k=shape.at("K"),n=shape.at("N");
    if(!S().gemv_kinds.count(kind))continue;
    auto app=std::make_unique<npu_app>(S().gemv_kinds.at(kind).manager->create_app());
    ::iron::load_sequence(*app,S().assets+"/"+shape.at("insts").get<std::string>());
    S().gemv_apps[{kind,k,n}]=std::move(app);
  }
  size_t released=0;
  std::map<std::string,bool> paired;
  if(spec.contains("pairs"))for(const auto& pair:spec.at("pairs")){
    const auto combined=pair.at("name").get<std::string>(),gate=pair.at("gate").get<std::string>(),up=pair.at("up").get<std::string>();
    const size_t k=pair.at("K"),n=pair.at("N"),s=gemv_stride(16),blocks=k/256;
    const auto tg=S().source->weights.tensor(gate),tu=S().source->weights.tensor(up);
    require(int(tg.type)==16 && int(tu.type)==16 && tg.row_count==n && tu.row_count==n && tg.row_bytes==blocks*s && tu.row_bytes==blocks*s && n%256==0,
            ("GEMV pair geometry differs: "+combined).c_str());
    auto& g=S().gemv[combined];g.kind=16;g.k=k;g.n=2*n;g.app=S().gemv_apps.at({16,k,2*n}).get();
    if(S().prompt_gemv)g.app_m=prompt_apps.at({16,k,2*n});
    set_split(g);
    g.bo_full=S().bo_full;
    if(!g.bo_full && S().prompt_gemv && g.n_npu<g.n && g.n_npu>0)g.app_m_part=prompt_apps.at({16,k,g.n_npu});
    // Same lossless permutation; gate rows 0..N-1, up rows N..2N-1. P6 hybrid:
    // BO rows [0,bo_rows); CPU rows from the BO (full) or in place in the mapping.
    const size_t bo_rows=g.bo_full?2*n:g.n_npu;
    if(bo_rows>0){
      g.packed=S().gemv_kinds.at(16).manager->template create_bo_buffer<uint8_t>(bo_rows*blocks*s);
      uint8_t* dst=g.packed.data();
      for(int half=0;half<2;++half){const auto& t=half?tu:tg;const uint8_t* src=t.bytes().data();
        for(size_t r=0;r<n;++r){const size_t row=r+half*n;if(row>=bo_rows)break;
          for(size_t kb=0;kb<blocks;++kb)std::memcpy(dst+((row/32)*blocks+kb)*32*s+(row%32)*s,src+r*t.row_bytes+kb*s,s);}}
      g.packed.sync_to_device();S().packed_bytes+=bo_rows*blocks*s;
    }
    for(size_t row=g.n_npu;row<2*n;++row){
      if(g.bo_full)g.cpu_rows.push_back(g.packed.data()+(row/32)*blocks*32*s+(row%32)*s);
      else g.cpu_rows.push_back((row<n?tg:tu).bytes().data()+(row%n)*tg.row_bytes);
    }
    g.cpu_stride=g.bo_full?32*s:s;set_prompt_split(g,prompt_apps);
    released+=release_range(tg.bytes().data(),std::min(bo_rows,n)*tg.row_bytes)
             +release_range(tu.bytes().data(),(bo_rows>n?bo_rows-n:0)*tu.row_bytes);
    S().alias[gate]={combined,0};S().alias[up]={combined,n};paired[gate]=paired[up]=true;
  }
  for(const auto& entry:spec.at("tensors")){
    const auto name=entry.at("name").get<std::string>();const int kind=entry.at("kind");
    if(cpu_matrix(name) || paired.count(name))continue;  // CPU route, or packed with its pair
    const size_t k=entry.at("K"),n=entry.at("N"),s=gemv_stride(kind),blocks=k/256;
    const auto t=S().source->weights.tensor(name);
    require(spec.at("rows_per_group").get<int>()==32,"GEMV layout differs");
    require(int(t.type)==kind && t.row_count==n && t.row_bytes==blocks*s && n%256==0,("GEMV tensor geometry differs: "+name).c_str());
    auto& g=S().gemv[name];g.kind=kind;g.k=k;g.n=n;g.app=S().gemv_apps.at({kind,k,n}).get();
    if(S().prompt_gemv){const auto found=prompt_apps.find({kind,k,n});if(found!=prompt_apps.end())g.app_m=found->second;}
    set_split(g);
    g.bo_full=S().bo_full || g.n_npu==n;
    if(!g.bo_full && S().prompt_gemv && g.n_npu>0)g.app_m_part=prompt_apps.at({kind,k,g.n_npu});
    const uint8_t* src=t.bytes().data();const size_t bo_rows=g.bo_full?n:g.n_npu;
    if(bo_rows>0){
      g.packed=S().gemv_kinds.at(kind).manager->template create_bo_buffer<uint8_t>(bo_rows*blocks*s);
      uint8_t* dst=g.packed.data();
      // Lossless permutation [N][K/256] -> [N/32][K/256][32]; bytes are unchanged.
      for(size_t row=0;row<bo_rows;++row)for(size_t kb=0;kb<blocks;++kb)
        std::memcpy(dst+((row/32)*blocks+kb)*32*s+(row%32)*s,src+row*t.row_bytes+kb*s,s);
      g.packed.sync_to_device();S().packed_bytes+=bo_rows*blocks*s;
    }
    for(size_t row=g.n_npu;row<n;++row)
      g.cpu_rows.push_back(g.bo_full?g.packed.data()+(row/32)*blocks*32*s+(row%32)*s:src+row*t.row_bytes);
    g.cpu_stride=g.bo_full?32*s:s;set_prompt_split(g,prompt_apps);
    released+=bo_rows==n?release_pages(t):release_range(src,bo_rows*t.row_bytes);
  }
  header_print("P41","GEMV_LOADED released_mmap_bytes="+std::to_string(released)+" pairs="+std::to_string(S().alias.size()/2)+" npu_frac="+std::to_string(S().npu_frac)+" bo_full="+std::to_string(S().bo_full)+" prompt_npu_frac="+std::to_string(S().prompt_npu_frac)+" cpu_threads="+std::to_string(S().split_threads)+" prompt_gemv_M="+std::to_string(S().prompt_gemv?S().prompt_m:0)+" gemv_images="+std::to_string(S().gemv_kinds.size()+S().prompt_kinds.size())+"  tensors="+std::to_string(S().gemv.size())+" images="+std::to_string(S().gemv_kinds.size())
               +" shapes="+std::to_string(S().gemv_apps.size())+" packed_bytes="+std::to_string(S().packed_bytes)
               +" load_ms="+std::to_string(int(ms_since(start))));
  gemv_selftest();
}
inline void matrix(const std::string& name,buffer<bf16>& input,buffer<bf16>& output,
                   int effective,int offset,int padded,bool gelu=false,size_t first=0,size_t rows=0){
  if(effective==1 && first==0 && rows==0 && (has_gemv(name) || cpu_matrix(name))){
    // P4.1: one new token. Rows outside the token stay zero, as the padded
    // GEMM produced them from zero input rows.
    const auto branch_start=clock_type::now();
    const auto tensor=S().source->weights.tensor(name);
    struct {size_t k,n;} g{width(tensor),tensor.row_count};
    require(input.size()>=size_t(offset+1)*g.k && output.size()>=size_t(padded)*g.n,"GEMV projection buffer is too short");
    if(input.has_bo())input.sync_from_device();
    static bool reported=false;
    if(!reported){reported=true;header_print("P41","GEMV_ROUTE padded="+std::to_string(padded)+" offset="+std::to_string(offset));}
    if(!S().skip_zero)std::memset(output.data(),0,size_t(padded)*g.n*2);
    bf16* row=output.data()+size_t(offset)*g.n;const bf16* in=input.data()+size_t(offset)*g.k;
    if(S().kv_pending && (name==S().kv_k || name==S().kv_v)){
      // Prefetched on the worker thread from the same input (checked bitwise).
      const auto wait_start=clock_type::now();S().kv_worker->wait();S().t_kv_wait+=ms_since(wait_start);
      if(S().kv_input.size()==g.k && std::memcmp(S().kv_input.data(),in,g.k*2)==0){
        const auto& r=name==S().kv_k?S().kv_out_k:S().kv_out_v;
        require(r.size()==g.n,"Prefetched K/V size mismatch");std::memcpy(row,r.data(),g.n*2);++S().kv_hits;
        (name==S().kv_k?S().kv_k:S().kv_v).clear();
        if(S().kv_k.empty() && S().kv_v.empty())S().kv_pending=false;
      }else{S().kv_pending=false;S().kv_k.clear();S().kv_v.clear();cpu_gemv(name,in,row);}
    }else if(cpu_matrix(name))cpu_gemv(name,in,row);
    else{
      const auto q=name.find(".attn_q.");
      if(S().overlap && S().cpu_kv && q!=std::string::npos && S().gemv.at(name).n_npu>0){  // only while Q uses the NPU
        S().kv_worker->wait();
        S().kv_k=std::string(name).replace(q,8,".attn_k.");S().kv_v=std::string(name).replace(q,8,".attn_v.");
        S().kv_input.assign(in,in+g.k);
        const size_t nk=S().source->weights.tensor(S().kv_k).row_count,nv=S().source->weights.tensor(S().kv_v).row_count;
        S().kv_out_k.resize(nk);S().kv_out_v.resize(nv);
        S().kv_pending=true;S().kv_worker->run([]{
          cpu_gemv(S().kv_k,S().kv_input.data(),S().kv_out_k.data());cpu_gemv(S().kv_v,S().kv_input.data(),S().kv_out_v.data());});
      }
      gemv_named(name,in,row);
    }
    if(gelu)for(size_t i=0;i<g.n;++i)row[i]=bf16(gelu_tanh(float(row[i])));
    if(output.has_bo())output.sync_to_device();++S().projections;
    S().t_branch+=ms_since(branch_start);
    return;
  }
  if(effective>1 && first==0 && rows==0 && S().prompt_gemv && (cpu_matrix(name) || (has_gemv(name) &&
     S().gemv.at(S().alias.count(name)?S().alias.at(name).first:name).app_m))){
    // P6: prompt rows in blocks of prompt_m through the prompt GEMV; each row
    // gets the same result as the single-token GEMV. Padded rows stay zero.
    const auto branch_start=clock_type::now();
    const auto tensor=S().source->weights.tensor(name);const size_t k=width(tensor),n=tensor.row_count;
    require(offset>=0 && offset+effective<=padded && input.size()>=size_t(offset+effective)*k && output.size()>=size_t(padded)*n,
            "Prompt GEMV buffer is too short");
    if(input.has_bo())input.sync_from_device();
    static bool reported=false;
    if(!reported){reported=true;header_print("P6","PROMPT_GEMV_ROUTE rows="+std::to_string(effective)+" M="+std::to_string(S().prompt_m));}
    std::memset(output.data(),0,size_t(padded)*n*2);
    for(size_t start=0;start<size_t(effective);start+=S().prompt_m){
      const size_t count=std::min(S().prompt_m,size_t(effective)-start);
      const bf16* in=input.data()+(size_t(offset)+start)*k;bf16* out=output.data()+(size_t(offset)+start)*n;
      if(cpu_matrix(name))for(size_t r=0;r<count;++r)cpu_gemv(name,in+r*k,out+r*n);
      else gemv_named_m(name,in,count,out);
    }
    if(gelu)for(size_t r=0;r<size_t(effective);++r){bf16* row=output.data()+(size_t(offset)+r)*n;
      for(size_t i=0;i<n;++i)row[i]=bf16(gelu_tanh(float(row[i])));}
    if(output.has_bo())output.sync_to_device();++S().projections;
    S().t_branch+=ms_since(branch_start);
    return;
  }
  const auto matrix_start=clock_type::now();
  {static std::set<std::string> seen;const auto key=name+" eff="+std::to_string(effective)+" rows="+std::to_string(rows);
   if(seen.insert(key).second && seen.size()<40)header_print("P6","OLD_ROUTE "+key);}
  const auto tensor=S().source->weights.tensor(name);const size_t k=width(tensor),n=rows?rows:tensor.row_count;
  const int m=(padded+511)/512*512;
  require(m<=int(max_m) && k<=max_k && n<=max_n && effective>0 && offset>=0 && offset+effective<=padded,"Unsupported full-model projection geometry");
  require(input.size()>=size_t(offset+effective)*k && output.size()>=size_t(padded)*n,"Full-model projection buffer is too short");
  if(input.has_bo())input.sync_from_device();std::memset(S().a.data(),0,size_t(m)*k*2);
  std::memcpy(S().a.data()+size_t(offset)*k,input.data()+size_t(offset)*k,size_t(effective)*k*2);S().a.sync_to_device();
  load_matrix(name,tensor,first,n);mm_sequence(m,k,n,gelu);
  require(S().mm(S().a,S().weights,S().c)==ERT_CMD_STATE_COMPLETED,"GGUF BF16 NPU projection failed");
  S().c.sync_from_device();std::memcpy(output.data(),S().c.data(),size_t(padded)*n*2);if(output.has_bo())output.sync_to_device();++S().projections;
  S().t_matrix+=ms_since(matrix_start);
}
inline void projection_selftest(){
  const auto bytes=read_file(S().assets+"/matrix-selftest.json");
  const auto cases=nlohmann::json::parse(bytes.begin(),bytes.end());
  for(const auto& entry:cases){
    const auto name=entry.at("tensor").get<std::string>();const size_t k=entry.at("K").get<size_t>();
    const size_t n=entry.at("N").get<size_t>(),column=entry.at("second_column").get<size_t>();
    buffer<bf16> a(2*k),c(2*n);std::memset(a.data(),0,2*k*2);a[17]=bf16(1.0f);a[k+column]=bf16(1.0f);
    header_print("P4FULL","MATRIX_SELFTEST_BEGIN tensor="+name+" K="+std::to_string(k)+" N="+std::to_string(n)+" precision=high");
    matrix(name,a,c,2,0,2,false,0,n);
    const auto expected=read_file(S().assets+"/"+entry.at("expected").get<std::string>());
    require(expected.size()==4*n,"Invalid matrix basis fixture size");
    size_t mismatches=0,first=0;
    const auto* actual=reinterpret_cast<const uint16_t*>(c.data());
    for(size_t i=0;i<2*n;++i){
      uint16_t wanted;std::memcpy(&wanted,expected.data()+2*i,2);
      // Dot-product accumulation may canonicalize -0. Every nonzero BF16
      // value still has to match exactly; no numerical tolerance is used.
      const bool both_zero=((actual[i]|wanted)&0x7fff)==0;
      if(actual[i]!=wanted && !both_zero){if(!mismatches)first=i;++mismatches;}
    }
    if(mismatches){
      uint16_t wanted;std::memcpy(&wanted,expected.data()+2*first,2);
      if(!S().diagnostic.empty()){
        std::filesystem::create_directories(S().diagnostic);
        const auto prefix=S().diagnostic+"/matrix-basis";
        auto save=[&](const std::string& suffix,const void* data,size_t size){std::ofstream f(prefix+suffix,std::ios::binary);require(bool(f.write(static_cast<const char*>(data),size)),"Cannot save matrix diagnostic");};
        save("-actual.u16",c.data(),4*n);save("-expected.u16",expected.data(),expected.size());
        save("-input.u16",S().a.data(),size_t(512)*k*2);save("-weights.u16",S().weights.data(),n*k*2);
        std::ofstream f(prefix+".json");f<<nlohmann::json({{"tensor",name},{"M",512},{"K",k},{"N",n},{"second_column",column},
          {"precision","high"},{"mismatches",mismatches},{"first_mismatch",first},{"actual_bits",actual[first]},{"expected_bits",wanted}}).dump(2)<<'\n';
      }
      throw std::runtime_error("GGUF NPU matrix basis self-test failed: "+name+" mismatches="+std::to_string(mismatches)+" first="+std::to_string(first)+" actual_bits="+std::to_string(actual[first])+" expected_bits="+std::to_string(wanted));
    }
    header_print("P4FULL","MATRIX_BASIS_CASE_PASS tensor="+name+" state=4");
  }
  header_print("P4FULL","MATRIX_SELFTEST_PASS formats=IQ2_XXS,Q2_K,Q4_K,Q5_K,BF16 state=4");
}
inline std::string layer_name(const char* suffix){return "blk."+std::to_string(S().layer)+"."+suffix+".weight";}
template<class Shape>
void project(const char* suffix,buffer<bf16>& input,buffer<bf16>& output,const Shape& s,bool gelu=false){matrix(layer_name(suffix),input,output,s.L_effective,s.L_offset,s.L_padded,gelu);}
struct ProjectionRun {
  std::function<void()> action;bool done=false;
  void start(){action();done=true;}
  int wait(){require(done,"Projection wait before successful NPU completion");return 4;}
};
template<class Shape>
ProjectionRun deferred(const char* suffix,buffer<bf16>& input,buffer<bf16>& output,const Shape& shape){
  return {[suffix,&input,&output,shape](){project(suffix,input,output,shape);},false};
}
inline void vector(const std::string& name,bf16* dest,size_t elements){
  auto t=S().source->weights.tensor(name);require(t.type==0 && t.size==elements*4,"Invalid GGUF norm vector");
  for(size_t i=0;i<elements;++i){float value;std::memcpy(&value,t.bytes().data()+i*4,4);dest[i]=bf16(value);}
}
template<class Desc,class Types,class RMS,class Rope,class Scales>
void load_vectors(Desc& desc,const Types& types,RMS& rms,Rope& rope,Scales& scales,bf16* final_norm){
  for(int i=0;i<35;++i){
    const auto prefix="blk."+std::to_string(i)+".";const auto type=types[i];auto& w=desc.weight_desc(type);
    const char* names[]={"attn_norm.weight","post_attention_norm.weight","ffn_norm.weight","post_ffw_norm.weight"};
    for(int n=0;n<4;++n)vector(prefix+names[n],rms[i].data()+n*1536,1536);
    vector(prefix+"attn_q_norm.weight",rope[i].data()+desc.get_q_norm_offset(type),desc.get_DH(type));
    vector(prefix+"attn_k_norm.weight",rope[i].data()+desc.get_k_norm_offset(type),desc.get_DH(type));
    vector(prefix+"post_norm.weight",rope[i].data()+desc.get_post_pli_norm_offset(type),1536);
    vector("per_layer_proj_norm.weight",rope[i].data()+desc.get_pli_norm_offset(type),256);
    bf16 scale;vector(prefix+"layer_output_scale.weight",&scale,1);scales[i]=float(scale);
    for(auto* norm:w.rms_all())norm->load();
    rms[i].sync_to_device();rope[i].sync_to_device();
  }
  vector("output_norm.weight",final_norm,1536);
  header_print("P4FULL","WEIGHTS_LOADED source=GGUF layers=35 persistent_Q4NX_projection_bytes=0");
}
inline void head(buffer<bf16>& normalized,buffer<bf16>& logits,float cap){
  const auto head_start=clock_type::now();
  if(has_gemv("token_embd.weight") || cpu_matrix("token_embd.weight")){
    // P4.1: whole vocabulary in one GEMV over the packed Q5_K table.
    std::vector<bf16> raw(262144);
    if(cpu_matrix("token_embd.weight"))cpu_gemv("token_embd.weight",normalized.data(),raw.data());
    else gemv("token_embd.weight",normalized.data(),raw.data());
    for(size_t i=0;i<262144;++i){float value=float(raw[i]);if(cap>0)value=cap*std::tanh(value/cap);logits[i]=bf16(value);}
    logits.sync_to_device();S().t_head+=ms_since(head_start);
    header_print("P41","TIME token_ms="+std::to_string(ms_since(S().token_start))+" gemv_ms="+std::to_string(S().t_gemv)
                 +" matrix_ms="+std::to_string(S().t_matrix)+" head_ms="+std::to_string(S().t_head)+" dispatch_ms="+std::to_string(S().t_dispatch)+" branch_ms="+std::to_string(S().t_branch)+" cpu_ms="+std::to_string(S().t_cpu)+" attn_ms="+std::to_string(S().t_attn)+" gemv_calls="+std::to_string(S().gemv_calls)
                 +" prompt_ms="+std::to_string(S().t_prompt)+" prompt_calls="+std::to_string(S().prompt_calls)
                 +" kv_wait_ms="+std::to_string(S().t_kv_wait)+" kv_hits="+std::to_string(S().kv_hits)
                 +" cpum_ms="+std::to_string(S().t_cpum)+" split_wait_ms="+std::to_string(S().t_split_wait)+" split_rows="+std::to_string(S().split_rows));
    S().t_gemv=S().t_matrix=S().t_head=S().t_dispatch=S().t_branch=S().t_cpu=S().t_attn=S().t_prompt=S().t_kv_wait=S().t_split_wait=S().t_cpum=0;S().gemv_calls=S().prompt_calls=S().kv_hits=S().split_rows=0;S().token_start=clock_type::now();
    header_print("P4FULL","TOKEN_LOGITS_DONE projections="+std::to_string(S().projections)+" dequant_batches="+std::to_string(S().decodes)+" state=4");
    return;
  }
  // Bounded head tiles; no full vocabulary-by-hidden expanded matrix.
  auto temporary=buffer<bf16>(8192);
  for(size_t first=0;first<262144;first+=8192){
    matrix("token_embd.weight",normalized,temporary,1,0,1,false,first,8192);
    for(size_t i=0;i<8192;++i){float value=float(temporary[i]);if(cap>0)value=cap*std::tanh(value/cap);logits[first+i]=bf16(value);}
  }
  logits.sync_to_device();header_print("P4FULL","TOKEN_LOGITS_DONE projections="+std::to_string(S().projections)+" dequant_batches="+std::to_string(S().decodes)+" state=4");
}
}

#undef FLM_OV_engine_init
#define FLM_OV_engine_init(expr,npu,config) ::p4full::reset()
#undef FLM_OV_prefill_layer_begin
#define FLM_OV_prefill_layer_begin(expr,desc,i,type,s) ([&](){::p4full::S().layer=(i);header_print("P4FULL","LAYER_BEGIN layer="+std::to_string(i)+" context="+std::to_string((s).L_begin));}())
#undef FLM_OV_dequant_qkv
#undef FLM_OV_dequant_o
#undef FLM_OV_dequant_up
#undef FLM_OV_dequant_gate
#undef FLM_OV_dequant_down
#define FLM_OV_dequant_qkv(...) ((void)0)
#define FLM_OV_dequant_o(...) ((void)0)
#define FLM_OV_dequant_up(...) ((void)0)
#define FLM_OV_dequant_gate(...) ((void)0)
#define FLM_OV_dequant_down(...) ((void)0)
#undef FLM_OV_q_swa_proj
#undef FLM_OV_q_global_proj
#undef FLM_OV_k_swa_proj
#undef FLM_OV_k_global_proj
#undef FLM_OV_v_swa_proj
#undef FLM_OV_v_global_proj
#undef FLM_OV_o_swa_proj
#undef FLM_OV_o_global_proj
#define FLM_OV_q_swa_proj(expr,desc,type,s) ::p4full::project("attn_q",bufs->hidden_state_buffer,bufs->q_buffer,s)
#define FLM_OV_q_global_proj FLM_OV_q_swa_proj
#define FLM_OV_k_swa_proj(expr,desc,type,s) ::p4full::deferred("attn_k",bufs->hidden_state_buffer,bufs->k_buffer,s)
#define FLM_OV_k_global_proj FLM_OV_k_swa_proj
#define FLM_OV_v_swa_proj(expr,desc,type,s) ::p4full::deferred("attn_v",bufs->hidden_state_buffer,bufs->v_buffer,s)
#define FLM_OV_v_global_proj FLM_OV_v_swa_proj
#define FLM_OV_o_swa_proj(expr,desc,type,s) ::p4full::project("attn_output",bufs->attn_out_buffer,bufs->hidden_state_buffer,s)
#define FLM_OV_o_global_proj FLM_OV_o_swa_proj
#undef FLM_OV_gate_proj
#undef FLM_OV_up_proj
#undef FLM_OV_down_proj
#define FLM_OV_gate_proj(expr,desc,wide,s) ::p4full::project("ffn_gate",bufs->hidden_state_buffer,bufs->gate_buffer,s,true)
#define FLM_OV_up_proj(expr,desc,wide,s) ::p4full::project("ffn_up",bufs->hidden_state_buffer,bufs->up_buffer,s)
#define FLM_OV_down_proj(expr,desc,wide,s) ::p4full::project("ffn_down",bufs->hid_buffer,bufs->hidden_state_buffer,s)
#define FLM_HAS_OVERRIDE_pli_down_proj FLM_PP_PROBE()
#define FLM_HAS_OVERRIDE_pli_gate_proj FLM_PP_PROBE()
#define FLM_HAS_OVERRIDE_pli_up_proj FLM_PP_PROBE()
#define FLM_OV_pli_down_proj(expr,desc,s) ::p4full::matrix("per_layer_model_proj.weight",bufs->hidden_state_buffer,bufs->pli_down_buffer,s.L_effective,s.L_offset,s.L_padded)
#define FLM_OV_pli_gate_proj(expr,desc,i,s) ::p4full::project("inp_gate",bufs->hidden_state_buffer,bufs->pli_gate_buffer,s,true)
#define FLM_OV_pli_up_proj(expr,desc,i,s) ::p4full::project("proj",bufs->pli_hid_buffer,bufs->hidden_state_buffer,s)
// P4.1: single-token attention hooks (see p4full::attn).
#define FLM_HAS_OVERRIDE_swa_attn_core FLM_PP_PROBE()
#define FLM_HAS_OVERRIDE_global_attn_core FLM_PP_PROBE()
#undef FLM_OV_swa_attn_core
#undef FLM_OV_global_attn_core
#define FLM_OV_swa_attn_core(expr,type,s,MAXL) ((void)::p4full::attn::run(bufs->attn_out_buffer,bufs->q_buffer,kv_cache_sliding_prefill,s,MAXL,this->desc,false,[&](){(void)(expr);}))
#define FLM_OV_global_attn_core(expr,type,s,MAXL) ((void)::p4full::attn::run(bufs->attn_out_buffer,bufs->q_buffer,kv_cache_global_prefill,s,MAXL,this->desc,true,[&](){(void)(expr);}))
