#pragma once
#include "p4_q5.hpp"
#include "embedding_q8_0.hpp"
#include <cstdlib>
#include <filesystem>
#include <cmath>

namespace p4compact {
struct EmbeddingSource {
  std::string model,index;
  Weights weights;
  EmbeddingSource(std::string file,std::string manifest):model(file),index(manifest),weights(file,manifest) {}
};
inline std::shared_ptr<EmbeddingSource> embedding_source() {
  const char* file=std::getenv("FLM_P4_GGUF_MODEL");
  const char* index=std::getenv("FLM_P4_GGUF_INDEX");
  require(file && *file && index && *index,"Compact embedding requires GGUF and manifest paths");
  static std::weak_ptr<EmbeddingSource> cache;
  auto owner=cache.lock();
  if(!owner) { owner=std::make_shared<EmbeddingSource>(file,index);cache=owner; }
  require(owner->model==file && owner->index==index,"Compact embedding source changed during model load");
  return owner;
}
class Embedding {
  size_t vocabulary,dimension;
  std::shared_ptr<EmbeddingSource> source;
  Tensor weight;
  buffer<bf16> output;
  float scale=1;
  std::string name;
  size_t calls=0;
  std::array<bool,2> captured{false,false};
public:
  Embedding(size_t vocab,size_t dim):vocabulary(vocab),dimension(dim),source(embedding_source()),output(dim) {}
  void init_weights(Q4NX&,const std::string& key) {
    // The existing SDK stores these scale factors inside Q8 weights. GGUF does
    // not: apply sqrt(D) to token and sqrt(PLI_D) to per-layer token embeddings.
    // The SDK applies the subsequent 1/sqrt(2) PLI combination itself.
    if(key=="model.embed_tokens") { name="token_embd.weight";scale=std::sqrt(float(dimension)); }
    else {
      require(key=="model.per_layer_token_embd" && dimension==35*256,"Unsupported compact embedding binding");
      name="per_layer_token_embd.weight";scale=16.0f;
    }
    weight=source->weights.tensor(name);
    require(weight.type==13 && weight.row_count==vocabulary && weight.row_bytes==dimension/256*176,"Compact embedding shape/type differs from engine");
    require(dimension%256==0,"Incomplete Q5_K embedding row");
    header_print("P4EMBED", "LOAD tensor="+name+" source=GGUF_Q5_K compact_bytes="+std::to_string(weight.size)+" persistent_Q8_bytes=0 row_elements="+std::to_string(dimension));
  }
  buffer<bf16> forward(int token) { lookup(token,output,true);return output; }
  void forward(int token,buffer<bf16>& destination) { lookup(token,destination,false); }
private:
  void lookup(int token,buffer<bf16>& destination,bool decode) {
    require(weight.owner && token>=0 && size_t(token)<vocabulary && destination.size()>=dimension,"Invalid compact embedding lookup");
    const auto row=weight.row(size_t(token));
    q5_bf16(row.bytes(),{reinterpret_cast<uint16_t*>(destination.data()),dimension},scale);
    const auto call=calls++;
    const auto phase=decode?"decode":"prefill";
    const char* capture=std::getenv("FLM_P4_EMBED_CAPTURE");
    if(capture && *capture && !captured[decode]) {
      std::filesystem::create_directories(capture);
      const auto prefix=std::string(capture)+"/"+name+"-"+phase;
      std::ofstream binary(prefix+".u16",std::ios::binary);
      require(bool(binary.write(reinterpret_cast<const char*>(destination.data()),dimension*2)),"Cannot capture compact embedding");
      std::ofstream metadata(prefix+".json");
      metadata<<nlohmann::json({{"tensor",name},{"token",token},{"call",call},{"phase",phase},{"elements",dimension},{"scale",scale},{"dtype","BF16_RNE"}}).dump(2)<<'\n';
      require(bool(metadata),"Cannot capture embedding metadata");
    }
    if(!captured[decode]) header_print("P4EMBED","ROW tensor="+name+" phase="+phase+" token="+std::to_string(token)+" call="+std::to_string(call)+" bytes="+std::to_string(row.size));
    captured[decode]=true;
  }
};
} // namespace p4compact
