"""P7: the whole-GGUF engine source (P4 adaptation) with fused-layer decode.

On top of iq2.full_engine.copy_full_engine:
- each layer's proj buffer is allocated with its IQ2P blob's size;
- forward() and prefill() run tokens through the 35 fused decode layers (p7_overrides.hpp);
- load_weights() loads GGUF vectors, the layer blobs and the layer scales, without
  P4's NPU dequant/GEMM self-tests;
- get_logits() uses the CPU Q5_K head.
"""
from pathlib import Path

from iq2.full_engine import copy_full_engine, replace_body


def _replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError('Engine anchor changed: ' + old)
    return text.replace(old, new)


def copy_p7_engine(original, destination):
    copy_full_engine(original, destination)
    cpp = Path(destination) / 'gemma4e_npu.cpp'
    text = cpp.read_text()
    text = _replace_once(text, 'proj_weights[layer_idx] = layer_app_manager->create_bo_buffer<u8>(64);',
                         'proj_weights[layer_idx] = layer_app_manager->create_bo_buffer<u8>(::p7::proj_bytes(layer_idx));')
    text = replace_body(text, 'buffer<bf16> gemma4e_npu::Impl::forward(int ids)',
                        '    return ::p7::forward(*this, ids);')
    text = replace_body(text, 'buffer<bf16> gemma4e_npu::Impl::prefill(std::vector<int>& ids, void* payload)',
                        '    if(payload){const auto* media=static_cast<const gemma4e_multi_modal_payload_t*>(payload);\n'
                        '      p4compact::require(media->image_payload.num_images==0 && media->audio_payload.num_audios==0,'
                        '"P7 accepts text only");}\n'
                        '    return ::p7::prefill(*this, ids);')
    text = replace_body(text, 'void gemma4e_npu::Impl::load_weights(Q4NX& q4nx)',
                        '    p4compact::require(D==1536 && num_hidden_layers==35 && vocab_size==262144,"Unsupported GGUF engine geometry");\n'
                        '    embedding->init_weights(q4nx,"model.embed_tokens");\n'
                        '    pli_embedding->init_weights(q4nx,"model.per_layer_token_embd");\n'
                        '    p4full::load_vectors(desc,layer_types,rms_weights,rope_rms_weights,layer_scale,x.data()+D);\n'
                        '    ::p7::load(*this);\n'
                        '    x.sync_to_device();clear_context();')
    text = replace_body(text, 'buffer<bf16> gemma4e_npu::Impl::get_logits(buffer<bf16>& predict)',
                        '    buffer<bf16> normalized(D);\n'
                        '    gemma4e_cpu_func::_rms_norm_batch(normalized.data(),predict.data(),x.data()+D,D,D,1,0,0);\n'
                        '    ::p7::head(normalized,logits,final_logit_softcapping);\n'
                        '    return logits_valid;')
    cpp.write_text(text)
