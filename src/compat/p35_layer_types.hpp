#pragma once
#include <stdexcept>

namespace p35engine {
// FastFlowLM uses bit masks, not the ordering of Python LayerType:
// bit 0 = global attention; bit 1 = shared/skip KV.
constexpr bool is_non_skip_swa(int type) { return type == 0; }

template <class Sequences>
auto sequence_for_engine_type(int type, int context, int max_l) {
  switch (type) {
    case 0: return Sequences::swa(context, max_l);
    case 1: return Sequences::global(context, max_l);
    case 2: return Sequences::swa_skip(context, max_l);
    case 3: return Sequences::global_skip(context, max_l);
    default: throw std::runtime_error("P35 unknown engine layer type");
  }
}
}  // namespace p35engine
