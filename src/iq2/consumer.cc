// Diagnostic local consumer: eight order-sensitive uint32 checksum lanes.
// This is a streaming check, not a projection or a lossless output encoding.
#include <stdint.h>
extern "C" void iq2_consume(const uint16_t *tile, uint32_t *summary, int32_t tile_index) {
    if (tile_index == 0)
        for (unsigned lane = 0; lane < 8; ++lane) summary[lane] = 0;
    for (unsigned i = 0; i < 1024; ++i) {
        const uint32_t position = uint32_t(tile_index) * 1024 + i + 1;
        summary[i & 7] += uint32_t(tile[i]) * position;
    }
}
