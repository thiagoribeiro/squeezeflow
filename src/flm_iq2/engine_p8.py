"""P8: P7.1's engine source with prefill() through the hybrid prompt path and forward()
through prompt-lookup speculation (p8_overrides.hpp)."""
from pathlib import Path

from flm_iq2.engine import _replace_once, copy_p7_engine


def copy_p8_engine(original, destination):
    copy_p7_engine(original, destination)
    cpp = Path(destination) / 'gemma4e_npu.cpp'
    text = _replace_once(cpp.read_text(), '    return ::p7::prefill(*this, ids);', '    return ::p8::prefill(*this, ids);')
    text = _replace_once(text, '    return ::p7::forward(*this, ids);', '    return ::p8::forward(*this, ids);')
    text = _replace_once(text, '    ::p7::load(*this);\n', '    ::p7::load(*this);\n    ::p8::load(*this);\n')
    cpp.write_text(text)
