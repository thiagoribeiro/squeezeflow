// Consume one 1024-weight BF16 tile locally; emit 128 bfp16ebs8 blocks.
// Byte order matches aie.utils.bfp.encode(..., rounding="floor").
#include <stdint.h>
#include <aie_api/aie.hpp>

extern "C" void iq2_bf16_to_bfp(const uint16_t *words, bfp16ebs8 *packed) {
    const auto saved = aie::swap_rounding(aie::rounding_mode::floor);
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> output(packed);
    for (unsigned offset = 0; offset < 1024; offset += 64) {
        const auto values = aie::load_v<64>(reinterpret_cast<const bfloat16 *>(words + offset));
        const aie::accum<accfloat, 64> expanded(values);
        output << expanded.to_vector<bfp16ebs8>();
    }
    aie::set_rounding(saved);
}
