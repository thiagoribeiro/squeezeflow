"""Audited SDK source adaptation for the whole-GGUF functional engine path."""
from pathlib import Path
import hashlib
import shutil
from .engine_trace import ORIGINAL_SHA256


def replace_body(text,signature,body):
    if text.count(signature)!=1:raise ValueError('Engine function anchor changed: '+signature)
    opening=text.index('{',text.index(signature));depth=0
    for end in range(opening,len(text)):
        depth+=(text[end]=='{')-(text[end]=='}')
        if depth==0:return text[:opening+1]+'\n'+body+'\n'+text[end:]
    raise ValueError('Incomplete engine function: '+signature)


def copy_full_engine(original,destination):
    original,destination=Path(original),Path(destination)
    if hashlib.sha256((original/'gemma4e_npu.cpp').read_bytes()).hexdigest()!=ORIGINAL_SHA256:
        raise ValueError('SDK engine differs from the audited version')
    shutil.copytree(original,destination,dirs_exist_ok=True)
    header=destination/'gemma4e_npu_detail.hpp';text=header.read_text()
    if text.count('std::unique_ptr<embedding_q8_0>')!=2:raise ValueError('Embedding members changed')
    header.write_text(text.replace('#include "embedding_q8_0.hpp"','#include "p4_embedding.hpp"')
                     .replace('std::unique_ptr<embedding_q8_0>','std::unique_ptr<p4compact::Embedding>'))
    cpp=destination/'gemma4e_npu.cpp';text=cpp.read_text()
    text=text.replace('std::make_unique<embedding_q8_0>','std::make_unique<p4compact::Embedding>')
    allocations={
      'create_bo_buffer<u8>(proj_buffer_size)':'create_bo_buffer<u8>(64)',
      'create_bo_buffer<bf16>(PLI_D * D * 2)':'create_bo_buffer<bf16>(64)',
      'create_bo_buffer<bf16>(num_hidden_layers * PLI_D * D)':'create_bo_buffer<bf16>(64)',
      'create_bo_buffer<u8>(desc.get_lm_head_w_size())':'create_bo_buffer<u8>(64)',
    }
    for old,new in allocations.items():
        if text.count(old)!=1:raise ValueError('Persistent allocation anchor changed: '+old)
        text=text.replace(old,new)
    begin=text.index('    this->sequence->gen_lm_head_seq(')
    end=text.index('    // empty seq for preload',begin)
    text=text[:begin]+'    // Whole-GGUF head uses bounded Q5_K tiles.\n'+text[end:]
    text=replace_body(text,'void gemma4e_npu::Impl::set_context_length(int L)',
      '    p4compact::require(L>=0 && L<=MAX_L,"GGUF context out of bounds");\n'
      '    current_context_length=L;dirty_rows=std::max(dirty_rows,size_t(L));')
    text=replace_body(text,'buffer<bf16> gemma4e_npu::Impl::forward(int ids)',
      '    std::vector<int> next{ids};\n'
      '    header_print("P4FULL","DECODE_WITH_PREFILL context="+std::to_string(current_context_length));\n'
      '    return prefill(next,nullptr);')
    text=replace_body(text,'buffer<bf16> gemma4e_npu::Impl::get_logits(buffer<bf16>& predict)',
      '    buffer<bf16> normalized(D);\n'
      '    gemma4e_cpu_func::_rms_norm_batch(normalized.data(),predict.data(),x.data()+D,D,D,1,0,0);\n'
      '    p4full::head(normalized,logits,final_logit_softcapping);\n'
      '    return logits_valid;')
    text=replace_body(text,'void gemma4e_npu::Impl::load_weights(Q4NX& q4nx)',
      '    p4compact::require(D==1536 && num_hidden_layers==35 && vocab_size==262144,"Unsupported GGUF engine geometry");\n'
      '    embedding->init_weights(q4nx,"model.embed_tokens");\n'
      '    pli_embedding->init_weights(q4nx,"model.per_layer_token_embd");\n'
      '    p4full::initialize(npu,gemma4e_image_encoder.get(),config);\n'
      '    p4full::load_vectors(desc,layer_types,rms_weights,rope_rms_weights,layer_scale,x.data()+D);\n'
      '    x.sync_to_device();clear_context();')
    text=text.replace('    int L_in = ids.size();',
      '    if(payload){const auto* media=static_cast<const gemma4e_multi_modal_payload_t*>(payload);\n'
      '      p4compact::require(media->image_payload.num_images==0 && media->audio_payload.num_audios==0,"Whole-GGUF prototype currently accepts text only");}\n'
      '    payload=nullptr;\n    int L_in = ids.size();',1)
    cpp.write_text(text)
    prefill=destination/'gemma4e_prefill.hpp';text=prefill.read_text()
    for name in ['qkv_weights','o_weights','gate_weights','up_weights','down_weights']:
        # The original expansion buffers are superseded by one bounded matrix scratch.
        import re
        pattern=r'(this->'+name+r'\s*= dequant_app_manager->create_bo_buffer<bf16>)\([^;]+\);'
        text,count=re.subn(pattern,r'\1(1);',text)
        if count!=1:raise ValueError('Prefill expansion allocation changed: '+name)
    prefill.write_text(text)
