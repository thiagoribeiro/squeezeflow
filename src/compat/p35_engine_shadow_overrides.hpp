#pragma once
#include "p35_engine_overrides.hpp"
#include "p35_shadow_stock_swa.h"
#include "p35_shadow_stock_global.h"
#include "p35_shadow_stock_swa_skip.h"
#include "p35_shadow_stock_global_skip.h"
#include "nlohmann/json.hpp"

// Diagnostic only: run three implementations on private copies before the
// real mixed runlist. The vendor output supplies the next shadow layer input.
namespace p35shadow {
using json = nlohmann::json;
struct State {
  npu_app_manager* vendor = nullptr;
  npu_app_manager* stock = nullptr;
  std::array<npu_app,4> vendors, stocks;
  std::string directory;
  int step = 0;
  int request = 0;
  int last_context = -1;
  int target_trial = 1;
  int max_steps = 4;
  bool include_stock = true;
  bool stopped = false;
  std::optional<buffer<uint8_t>> expected_x;
  std::map<int,buffer<uint8_t>> expected_kv;
  json report = {{"status","collecting"},{"steps",json::array()},
                 {"engine_passthrough_accepted",false},{"IQ2_enabled",false}};
};
inline auto& storage() { static auto value = std::make_unique<State>(); return value; }
inline State& S() { return *storage(); }
inline int env_number(const char* name,int fallback,int maximum) {
  const char* text=std::getenv(name);
  if (!text) return fallback;
  size_t end=0;
  const int value=std::stoi(text,&end);
  ::iron::require(end==std::string(text).size() && value>=1 && value<=maximum,"Invalid shadow probe parameter: "+std::string(name));
  return value;
}
inline void save() {
  std::filesystem::create_directories(S().directory);
  std::ofstream file(S().directory + "/result.json");
  ::iron::require(file.good() && bool(file << S().report.dump(2) << '\n'), "Shadow report write failed");
}
template<class Npu,class Config> void init(Npu* npu,const Config& config) {
  storage() = std::make_unique<State>();
  const char* directory = std::getenv("FLM_P35_SHADOW_DIR");
  ::iron::require(directory && *directory,"Shadow diagnostic requires FLM_P35_SHADOW_DIR");
  S().directory = directory;
  S().target_trial=env_number("FLM_P35_SHADOW_TRIAL",1,10);
  S().max_steps=env_number("FLM_P35_SHADOW_STEPS",4,31);
#ifdef P35_SHADOW_RMS_EXPRESSION
  S().include_stock=false;
  const char* rms_variant="expression";
#else
  const char* rms_variant="sdk";
#endif
  S().report["probe_config"]={{"target_trial",S().target_trial},{"max_steps",S().max_steps},
      {"include_stock",S().include_stock},{"rms_variant",rms_variant}};
  S().vendor = npu->register_xclbin(utils::path_join(config.exec_path,"xclbins",config.model_name,"shadow_vendor.xclbin"));
  if (S().include_stock) S().stock = npu->register_xclbin(utils::path_join(config.exec_path,"xclbins",config.model_name,"shadow_stock.xclbin"));
  for (int t=0;t<4;++t) {
    S().vendors[t] = S().vendor->create_app();
    if (S().include_stock) S().stocks[t] = S().stock->create_app();
  }
  save();
  header_print("P35SHADOW","INIT private_buffers=true rms="+std::string(rms_variant)+
    " trial="+std::to_string(S().target_trial)+" max_steps="+std::to_string(S().max_steps));
}
struct Sequences {
  static auto swa(int c,int m) { return iron::seq::p35_shadow_stock_swa::generate_txn_main_sequence(c,m); }
  static auto global(int c,int m) { return iron::seq::p35_shadow_stock_global::generate_txn_main_sequence(c,m); }
  static auto swa_skip(int c,int m) { return iron::seq::p35_shadow_stock_swa_skip::generate_txn_main_sequence(c,m); }
  static auto global_skip(int c,int m) { return iron::seq::p35_shadow_stock_global_skip::generate_txn_main_sequence(c,m); }
};
inline std::vector<uint8_t> snapshot(bytes& source) {
  source.sync_from_device();
  return {source.data(),source.data()+source.size()};
}
template<class Npu> auto clone(Npu* npu,const std::vector<uint8_t>& data) {
  auto result=npu->template create_bo_buffer<uint8_t>(data.size());
  std::memcpy(result.data(),data.data(),data.size());
  result.sync_to_device();
  return result;
}
inline json compare(bytes& left,bytes& right) {
  ::iron::require(left.size()==right.size() && left.size()%2==0,"Shadow output shape differs");
  left.sync_from_device(); right.sync_from_device();
  auto *a=reinterpret_cast<const uint16_t*>(left.data()), *b=reinterpret_cast<const uint16_t*>(right.data());
  size_t count=0;
  json first=json::array();
  for (size_t i=0;i<left.size()/2;++i) if (a[i]!=b[i]) { ++count; if(first.size()<8) first.push_back(i); }
  return {{"bits_equal",count==0},{"mismatched_elements",count},{"first_indices",first}};
}
inline bool is_exact(const json& comparison) { return comparison.at("bits_equal").get<bool>(); }
inline void write(const std::string& directory,const std::string& name,const std::vector<uint8_t>& data) {
  std::filesystem::create_directories(directory);
  std::ofstream file(directory+"/"+name,std::ios::binary);
  ::iron::require(file.good() && bool(file.write(reinterpret_cast<const char*>(data.data()),data.size())),"Shadow buffer write failed");
}
inline void dump(const std::string& directory,const std::string& name,bytes& buffer) { write(directory,name,snapshot(buffer)); }
inline void dispatch(npu_app& app,bytes& x,bytes& proj,bytes& rms,bytes& rope,bytes& kv) {
  ::iron::require(app(x,proj,rms,rope,kv)==ERT_CMD_STATE_COMPLETED,"Shadow layer did not complete");
}

template<class Npu,class Types,class Projections,class Buffers,class Generate>
void begin(Npu* npu,int token,int context,int max_l,const Types& types,
           bytes& x,Projections& proj,Buffers& rms,Buffers& rope,Buffers& kv,
           int last_global,int last_swa,Generate&& generate) {
  if (S().last_context<0 || context<=S().last_context) ++S().request;
  S().last_context=context;
  // Trial0 is warmup; select a measured request with an observed discrepancy.
  if (S().stopped || S().step>=S().max_steps || S().request!=S().target_trial+1) return;
  ++S().step;
  S().expected_x=clone(npu,snapshot(x));
  S().expected_kv.clear();
  json step={{"step",S().step},{"request_trial",S().request-1},{"token_id",token},{"context_len",context},{"max_l",max_l},{"layers",json::array()}};
  for (size_t index=0;index<types.size();++index) {
    const int type=int(types[index]);
    const int cache=(type&2) ? ((type&1)?last_global:last_swa) : int(index);
    if (!S().expected_kv.count(cache)) S().expected_kv.emplace(cache,clone(npu,snapshot(kv[cache])));
    auto& vx=*S().expected_x;
    auto& vk=S().expected_kv.at(cache);
    const auto input_x=snapshot(vx),input_kv=snapshot(vk);
    auto mx=clone(npu,input_x),mk=clone(npu,input_kv);
    std::optional<buffer<uint8_t>> sx,sk;
    if (S().include_stock) { sx=clone(npu,input_x); sk=clone(npu,input_kv); }
    auto& vendor=S().vendors.at(type);
    generate(vendor.seq(),type);
    dispatch(vendor,vx,proj[index],rms[index],rope[index],vk);
    if (S().include_stock) {
      auto& stock=S().stocks.at(type);
      auto words=p35engine::sequence_for_engine_type<Sequences>(type,context,max_l);
      ::iron::require(words.has_value(),"Shadow stock sequence generation failed");
      stock.seq()->from_vector(*words);
      dispatch(stock,*sx,proj[index],rms[index],rope[index],*sk);
    }
    dispatch(p35engine::layer(type,context,max_l),mx,proj[index],rms[index],rope[index],mk);
    json row={{"index",index},{"type",type},{"cache_index",cache},{"dispatches_completed",S().include_stock?3:2},
      {"vendor_vs_mixed",{{"x",compare(vx,mx)},{"kv",compare(vk,mk)}}}};
    bool equal=is_exact(row["vendor_vs_mixed"]["x"]) && is_exact(row["vendor_vs_mixed"]["kv"]);
    if (S().include_stock) {
      row["vendor_vs_stock"]={{"x",compare(vx,*sx)},{"kv",compare(vk,*sk)}};
      row["stock_vs_mixed"]={{"x",compare(*sx,mx)},{"kv",compare(*sk,mk)}};
      for (const auto& pair:{"vendor_vs_stock","stock_vs_mixed"})
        for (const auto& operand:{"x","kv"}) equal=equal && is_exact(row[pair][operand]);
    }
    step["layers"].push_back(row);
    if (!equal) {
      const auto directory=S().directory+"/first-layer-difference";
      write(directory,"x.u16",input_x); write(directory,"kv.u16",input_kv);
      dump(directory,"proj.bin",proj[index]); dump(directory,"rms.u16",rms[index]); dump(directory,"rope_rms.u16",rope[index]);
      dump(directory,"vendor-x.u16",vx); dump(directory,"vendor-kv.u16",vk);
      if (S().include_stock) { dump(directory,"stock-x.u16",*sx); dump(directory,"stock-kv.u16",*sk); }
      dump(directory,"mixed-x.u16",mx); dump(directory,"mixed-kv.u16",mk);
      std::ofstream metadata(directory+"/metadata.json");
      metadata << json({{"layer_index",index},{"layer_type_code",type},{"cache_index",cache},
        {"context_len",context},{"max_l",max_l},{"token_id",token},{"step",S().step},
        {"request_trial",S().target_trial},{"rms_variant",S().report["probe_config"]["rms_variant"]}}).dump(2);
      S().report["status"]="layer_difference_found";
      S().report["first_difference"]=row;
      S().stopped=true;
      S().expected_x.reset(); S().expected_kv.clear();
      header_print("P35SHADOW","LAYER_DIFFERENCE step="+std::to_string(S().step)+" index="+std::to_string(index)+" type="+std::to_string(type));
      break;
    }
  }
  S().report["steps"].push_back(step);
  save();
}

template<class Buffers> void complete(int context,bytes& x,Buffers& kv) {
  if (!S().expected_x) return;
  json result={{"context_len",context},{"x",compare(*S().expected_x,x)},{"kv",json::array()}};
  bool equal=is_exact(result["x"]);
  for (auto& [index,expected]:S().expected_kv) {
    const auto comparison=compare(expected,kv[index]);
    equal=equal && is_exact(comparison);
    result["kv"].push_back({{"cache_index",index},{"comparison",comparison}});
  }
  S().report["steps"].back()["actual_runlist_vs_shadow_vendor"]=result;
  if (!equal) {
    S().report["status"]="runlist_difference_found";
    S().stopped=true;
    const auto directory=S().directory+"/first-runlist-difference";
    dump(directory,"vendor-x.u16",*S().expected_x); dump(directory,"runlist-x.u16",x);
    for (auto& [index,expected]:S().expected_kv) {
      dump(directory,"vendor-kv-"+std::to_string(index)+".u16",expected);
      dump(directory,"runlist-kv-"+std::to_string(index)+".u16",kv[index]);
    }
    header_print("P35SHADOW","RUNLIST_DIFFERENCE context="+std::to_string(context));
  } else {
    S().report["status"]="no_difference_in_probed_steps";
    header_print("P35SHADOW","STEP_EXACT step="+std::to_string(S().step)+" layers=35");
  }
  S().expected_x.reset(); S().expected_kv.clear();
  save();
}
} // namespace p35shadow

#undef FLM_OV_engine_init
#define FLM_OV_engine_init(expr,npu,config) ([&]() { \
  static_assert(int(e_gemma4e_swa_layer)==0 && int(e_gemma4e_global_layer)==1 && \
    int(e_gemma4e_swa_layer_skip)==2 && int(e_gemma4e_global_layer_skip)==3); \
  ::p35engine::init(npu,config); ::p35shadow::init(npu,config); }())
#undef FLM_OV_p35_decode_begin
#define FLM_OV_p35_decode_begin(expr,token) ::p35engine::observed("shadow_begin",[&]() { \
  ::p35engine::capture(token,this->current_context_length,this->MAX_L,int(this->layer_types[0]), \
    this->x,this->proj_weights[0],this->rms_weights[0],this->rope_rms_weights[0],this->kv_caches[0]); \
  ::p35shadow::begin(this->npu,token,this->current_context_length,this->MAX_L,this->layer_types, \
    this->x,this->proj_weights,this->rms_weights,this->rope_rms_weights,this->kv_caches, \
    last_global_kv_cache_layer_idx,last_swa_kv_cache_layer_idx,[&](npu_sequence* seq,int type) { \
      this->sequence->gen_layer_seq(seq,this->current_context_length+1,static_cast<gemma4e_layer_type_t>(type)); }); })
#undef FLM_OV_p35_decode_complete
#define FLM_OV_p35_decode_complete(expr,context,preemption) ::p35engine::observed("shadow_complete",[&]() { \
  ::p35shadow::complete(context,this->x,this->kv_caches); ::p35engine::complete(context,preemption); })
