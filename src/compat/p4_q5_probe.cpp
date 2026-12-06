#include "p4_q5.hpp"
extern "C" int p4_q5_decode(const uint8_t* raw,size_t bytes,float* output) {
  try { p4compact::q5_f32({raw,bytes},{output,bytes/176*256});return 0; }
  catch(const std::exception&) {return 1;}
}
extern "C" int p4_q5_embedding(const uint8_t* raw,size_t bytes,uint16_t* output,float scale) {
  try { p4compact::q5_bf16({raw,bytes},{output,bytes/176*256},scale);return 0; }
  catch(const std::exception&) {return 1;}
}
