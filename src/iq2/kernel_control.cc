// Transfer/control run: consume the same input FIFO and write zero output.
// Includes FIFO and zero-generation costs; it is not a pure DMA measurement.
#include <stdint.h>
#if IQ2_VECTOR_AIE
#include <aie_api/aie.hpp>
#endif
extern "C" void iq2_decode(const uint8_t *input, uint16_t *output) {
#if IQ2_VECTOR_AIE
    const auto zero = aie::zeros<uint16_t, 32>();
    for (unsigned i = 0; i < 1024; i += 32) aie::store_v(output + i, zero);
#else
    for (unsigned i = 0; i < 1024; ++i) output[i] = 0;
#endif
}
