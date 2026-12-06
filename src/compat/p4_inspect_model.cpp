#include "p4_compact_weights.hpp"
#include <iostream>

int main(int argc,char** argv) {
  try {
    p4compact::require(argc==3,"Expected checkpoint and manifest");
    p4compact::Weights model(argv[1],argv[2]);
    auto q=model.tensor("blk.0.attn_q.weight",true);
    auto embedding=model.tensor("token_embd.weight");
    auto per_layer=model.tensor("per_layer_token_embd.weight");
    auto a=embedding.row(0),b=per_layer.row(0);
    auto last=per_layer.row(per_layer.row_count-1);
    nlohmann::json result={
      {"shared_readonly_mapping",q.owner==embedding.owner && q.owner==per_layer.owner},
      {"IQ2_Q_payload_bytes",q.size},{"token_embedding_row_bytes",a.size},
      {"per_layer_embedding_row_bytes",b.size},{"last_per_layer_embedding_row_bytes",last.size},
      {"token_row_crc32",p4compact::crc32(a.bytes())},{"per_layer_row_crc32",p4compact::crc32(b.bytes())},
      {"last_per_layer_row_crc32",p4compact::crc32(last.bytes())},
      {"engine_integrated",false},{"whole_model_inference",false}
    };
    std::cout<<result.dump(2)<<'\n';
    return 0;
  } catch(const std::exception& error) {
    std::cerr<<error.what()<<'\n';return 1;
  }
}
