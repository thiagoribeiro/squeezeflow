#pragma once
// Functional whole-GGUF path: NPU dequantization and BF16 matrix products,
// bounded projection scratch, existing attention/KV and frontend.
#include "overrides.hpp"
#include "p4_embedding.hpp"
#include "mmRuntimeSequence.hpp"
#include <functional>
#include <set>

namespace p4full {
using p4compact::require;
constexpr size_t batch=4096,max_k=12288,max_n=12288,max_m=512;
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
};
inline std::unique_ptr<State>& storage(){static auto value=std::make_unique<State>();return value;}
inline State& S(){return *storage();}
inline void projection_selftest();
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
}
inline size_t width(const p4compact::Tensor& t){
  require(t.row_count>0,"Expected GGUF matrix");
  if(t.type==30)return t.row_bytes/2;
  const size_t bytes=t.type==16?66:t.type==10?84:t.type==12?144:t.type==13?176:0;
  require(bytes!=0 && t.row_bytes%bytes==0,"Unsupported GGUF matrix format");return t.row_bytes/bytes*256;
}
inline void load_matrix(const p4compact::Tensor& t,size_t first,size_t rows){
  const size_t k=width(t),blocks=rows*k/256;
  require(k%256==0 && rows%64==0 && first<=t.row_count && rows<=t.row_count-first && rows*k<=S().weights.size(),"GGUF matrix exceeds bounded scratch");
  auto* destination=reinterpret_cast<uint16_t*>(S().weights.data());
  auto place=[&](size_t block,const uint16_t* values){
    const size_t row=block/(k/256),kb=block%(k/256);
    const size_t offset=((row/64)*(k/256)*64+kb*64+row%64)*256;
    std::memcpy(destination+offset,values,512);
  };
  if(t.type==30){
    for(size_t b=0;b<blocks;++b)place(b,reinterpret_cast<const uint16_t*>(t.bytes().data()+first*t.row_bytes+b*512));
  }else{
    const size_t bytes=t.type==16?66:t.type==10?84:t.type==12?144:176;
    for(size_t offset=0;offset<blocks;offset+=batch){
      const size_t count=std::min(batch,blocks-offset);
      std::memset(S().input.data(),0,batch*180);
      for(size_t b=0;b<batch;++b)S().input.data()[b*180]=uint8_t(t.type);
      for(size_t b=0;b<count;++b)std::memcpy(S().input.data()+b*180+4,t.bytes().data()+first*t.row_bytes+(offset+b)*bytes,bytes);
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
inline void matrix(const std::string& name,buffer<bf16>& input,buffer<bf16>& output,
                   int effective,int offset,int padded,bool gelu=false,size_t first=0,size_t rows=0){
  const auto tensor=S().source->weights.tensor(name);const size_t k=width(tensor),n=rows?rows:tensor.row_count;
  const int m=(padded+511)/512*512;
  require(m<=int(max_m) && k<=max_k && n<=max_n && effective>0 && offset>=0 && offset+effective<=padded,"Unsupported full-model projection geometry");
  require(input.size()>=size_t(offset+effective)*k && output.size()>=size_t(padded)*n,"Full-model projection buffer is too short");
  if(input.has_bo())input.sync_from_device();std::memset(S().a.data(),0,size_t(m)*k*2);
  std::memcpy(S().a.data()+size_t(offset)*k,input.data()+size_t(offset)*k,size_t(effective)*k*2);S().a.sync_to_device();
  load_matrix(tensor,first,n);mm_sequence(m,k,n,gelu);
  require(S().mm(S().a,S().weights,S().c)==ERT_CMD_STATE_COMPLETED,"GGUF BF16 NPU projection failed");
  S().c.sync_from_device();std::memcpy(output.data(),S().c.data(),size_t(padded)*n*2);if(output.has_bo())output.sync_to_device();++S().projections;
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
