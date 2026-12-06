"""Two narrow decode observation hooks in an extension-owned source copy."""

import hashlib

ORIGINAL_SHA256 = 'd1528590baae2eff1ec9f1ccd410920f0495b8ce96b0ea77557c85d3be03e5f7'


def instrument_engine(source):
    if hashlib.sha256(source.encode()).hexdigest() != ORIGINAL_SHA256:
        raise ValueError('Engine source differs from the audited SDK snapshot')
    begin = '    _process_embedding(ids);\n'
    end = '    DEBUG_BLOCK(2,\n        std::cout << std::endl;\n    header_print("info", "Finished executing all layers for the current token:"'
    if source.count(begin) != 1 or source.count(end) != 1:
        raise ValueError('Decode observation anchors changed')
    source = source.replace(begin, begin + '    FLM_OVERRIDE(p35_decode_begin, (void)0, ids);\n')
    return source.replace(end, '    FLM_OVERRIDE(p35_decode_complete, (void)0, this->current_context_length, this->npu->is_preemption_enabled());\n' + end)
