// Included after the validated fused_tile.cc; IQ2_M_ROWS is a compile-time tile.
extern "C" void iq2_mac_rows8(const uint16_t *activation, const bfp16ebs8 *weights,
                              float *state, uint16_t *output,
                              int32_t k_offset, int32_t first, int32_t last) {
    const auto saved = aie::swap_rounding(aie::rounding_mode::floor);
    const auto *a = reinterpret_cast<const bfloat16 *>(activation);
    auto *c = reinterpret_cast<bfloat16 *>(output);
    for (unsigned row = 0; row < IQ2_M_ROWS; row += 8) {
        aie::accum<accfloat, 64> acc = first ? aie::zeros<accfloat, 64>()
            : aie::accum<accfloat, 64>(aie::load_v<64>(state + row * 8));
        aie::block_vector_input_buffer_stream<bfp16ebs8, 64> b(weights);
        b.seek(k_offset / 8);
        for (unsigned k8 = 0; k8 < 32; k8 += 8) {
            const aie::accum<accfloat, 64> av(iq2_load8x8<32>(a + row * 32 + k8));
            acc = ::mac_8x8_8x8T(av.to_vector<bfp16ebs8>(), b.pop(), acc);
        }
        if (last) aie::store_v(c + row * 8, acc.to_vector<bfloat16>());
        else aie::store_v(state + row * 8, acc.to_vector<float>());
    }
    aie::set_rounding(saved);
}

// Diagnostic controls consume the same FIFOs but return zeros, not a projection.
extern "C" void iq2_zero_output(uint16_t *output) {
    for (unsigned i = 0; i < IQ2_M_ROWS * 8; i += 32)
        aie::store_v(output + i, aie::zeros<uint16_t, 32>());
}

extern "C" void iq2_zero_bfp(bfp16ebs8 *weights) {
    auto *bytes = reinterpret_cast<uint8_t *>(weights);
    for (unsigned i = 0; i < 2304; i += 32)
        aie::store_v(bytes + i, aie::zeros<uint8_t, 32>());
}
