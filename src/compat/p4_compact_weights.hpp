#pragma once
// Read-only compact GGUF storage for the future FastFlowLM loader hooks.
// This owns compressed bytes only; it does not implement model dispatch.
#include <nlohmann/json.hpp>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <memory>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace p4compact {
inline void require(bool ok,const char* message) { if(!ok) throw std::runtime_error(message); }
inline uint32_t crc32(std::span<const uint8_t> bytes) {
  uint32_t value=~uint32_t(0);
  for (auto byte:bytes) {
    value^=byte;
    for(int j=0;j<8;++j) value=(value>>1)^(0xedb88320u & (0u-(value&1u)));
  }
  return ~value;
}
struct Mapping {
  const uint8_t* data=nullptr;
  size_t size=0;
  ~Mapping() { if(data) munmap(const_cast<uint8_t*>(data),size); }
};
struct Tensor {
  std::shared_ptr<Mapping> owner;
  size_t offset=0,size=0;
  int type=0;
  size_t row_bytes=0,row_count=0;
  std::span<const uint8_t> bytes() const { return {owner->data+offset,size}; }
  Tensor row(size_t index) const {
    require(row_bytes>0 && index<row_count,"Invalid compact tensor row");
    return {owner,offset+index*row_bytes,row_bytes,type,0,0};
  }
};
class Weights {
  std::shared_ptr<Mapping> mapping=std::make_shared<Mapping>();
  std::unordered_map<std::string,Tensor> tensors;
public:
  Weights(const std::string& file,const std::string& manifest) {
    std::ifstream input(manifest);
    require(input.good(),"Cannot read compact manifest");
    const auto index=nlohmann::json::parse(input);
    require(index.at("schema_version")==1 && index.at("gguf_version")==3,"Unsupported compact manifest");
    int fd=open(file.c_str(),O_RDONLY|O_CLOEXEC);
    require(fd>=0,"Cannot open compact GGUF");
    struct stat info{};
    if(fstat(fd,&info)!=0) { close(fd); throw std::runtime_error("Cannot stat compact GGUF"); }
    const auto expected=index.at("source_size_bytes").get<size_t>();
    if(info.st_size<=0 || size_t(info.st_size)!=expected) { close(fd); throw std::runtime_error("GGUF file size changed"); }
    void* mapped=mmap(nullptr,expected,PROT_READ,MAP_PRIVATE,fd,0);
    close(fd);
    require(mapped!=MAP_FAILED,"Cannot map compact GGUF");
    mapping->data=static_cast<const uint8_t*>(mapped);mapping->size=expected;
    require(expected>=8 && std::memcmp(mapped,"GGUF\3\0\0\0",8)==0,"Invalid GGUF header");
    const auto prefix=index.at("data_offset").get<size_t>();
    require(prefix<expected && prefix<=64*1024*1024,"Invalid compact directory size");
    require(crc32({mapping->data,prefix})==index.at("metadata_crc32").get<uint32_t>(),"GGUF metadata changed");
    size_t previous_end=prefix;
    for (const auto& entry:index.at("tensors")) {
      const auto offset=entry.at("file_offset").get<size_t>();
      const auto span=entry.at("storage_span_bytes").get<size_t>();
      const auto size=entry.at("payload_bytes").is_null()?span:entry.at("payload_bytes").get<size_t>();
      require(offset>=previous_end && offset<expected && span<=expected-offset && size>0 && size<=span,"Invalid compact tensor bounds");
      previous_end=offset+span;
      const auto type=entry.at("ggml_type").get<int>();
      const auto& shape=entry.at("shape");
      require(shape.size()>0 && shape.size()<=4,"Invalid compact tensor shape");
      size_t elements=1;
      for(const auto& dimension:shape) {
        const auto value=dimension.get<size_t>();
        require(value>0 && elements<=std::numeric_limits<size_t>::max()/value,"Invalid compact tensor dimensions");
        elements*=value;
      }
      require(elements==entry.at("elements").get<size_t>(),"Compact tensor element count changed");
      size_t block=0,block_bytes=0;
      switch(type) {
        case 0:block=1;block_bytes=4;break;
        case 1:case 30:block=1;block_bytes=2;break;
        case 10:block=256;block_bytes=84;break;
        case 12:block=256;block_bytes=144;break;
        case 13:block=256;block_bytes=176;break;
        case 16:block=256;block_bytes=66;break;
      }
      if(block) {
        const auto row=entry.at("shape").at(0).get<size_t>();
        require(elements>0 && row>0 && row%block==0 && elements%block==0 && size/block_bytes==elements/block && size%block_bytes==0,"Invalid compact payload length");
      }
      const auto rows=block && entry.at("shape").size()==2?entry.at("shape").at(1).get<size_t>():0;
      require(!rows || size%rows==0,"Invalid compact row length");
      auto name=entry.at("name").get<std::string>();
      require(tensors.emplace(name,Tensor{mapping,offset,size,type,rows?size/rows:0,rows}).second,"Duplicate compact tensor");
    }
  }
  Tensor tensor(const std::string& name,bool require_iq2=false) const {
    auto found=tensors.find(name);
    require(found!=tensors.end(),"Compact tensor not found");
    require(!require_iq2 || found->second.type==16,"Tensor is not supported IQ2_XXS");
    return found->second;
  }
};
} // namespace p4compact
