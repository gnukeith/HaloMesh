// One 272-byte Engram row slot: 256 FP8 codes, 8 UE8M0 scales, 8 pad bytes.
// index is the slot ordinal, at most kEngramChunkRows*8, so every product below
// stays far inside 32 bits. No code reaches the FP8 NaN magnitude 127 and no
// scale reaches 255, so this fixture cannot reject on its own.
static void engram_operand_slot(uint8_t *slot, size_t index, unsigned variant) {
    for (unsigned d = 0; d < 256; ++d) {
        unsigned m = variant == 1 ? 0u
                   : variant == 2 ? (d % 32 ? d % 7 : 126u)
                   : unsigned((index * 31u + d * 7u + (d >> 5) * 13u) % 120u);
        slot[d] = uint8_t(m | (((index + d) & 1u) << 7));
    }
    for (unsigned g = 0; g < 8; ++g)
        slot[256 + g] = uint8_t(variant == 1 ? 116u : 100u + ((index + g * 5u) % 20u));
    std::fill_n(slot + 264, 8, uint8_t(0));
}

// The operand plane must reproduce the stock Engram projection bit for bit:
// the producer rounds each 32-value group once and the projection reads the
// stored scale instead of recomputing it. Expected values come from the stock
// producer and the stock FP8 projection only, never from the operand helpers.
static void test_engram_operand_differential() {
    if (!gpu_tests()) return;
    constexpr unsigned k = 2048, n = 25600;
    constexpr size_t plane = size_t(kEngramChunkRows) * k;
    oracle::DeviceOracle gpu;
    auto &e = gpu.e;
    hipStream_t stream;
    CHECK(hipStreamCreate(&stream) == hipSuccess);
    e.stream = stream;
    e.device_error = gpu.upload(std::vector<unsigned>{0});
    ops::set_ctx(stream, e.device_error);
    hm_context ctx{stream, e.device_error};

    std::vector<uint8_t> weights(size_t(n) * k), wscales(size_t((n + 31) / 32) * (k / 32));
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = uint8_t(((i * 131u + (i >> 17) * 17u) % 126u) | ((i & 1u) << 7));
    for (size_t i = 0; i < wscales.size(); ++i) wscales[i] = uint8_t(110 + (i % 16));
    std::vector<uint8_t> payload(size_t(kEngramChunkRows) * 8 * HM_ENGRAM_ROW_SLOT_BYTES);
    for (size_t s = 0; s < payload.size() / HM_ENGRAM_ROW_SLOT_BYTES; ++s)
        engram_operand_slot(payload.data() + s * HM_ENGRAM_ROW_SLOT_BYTES, s,
                            unsigned(s / 8) % 3u);

    hm_weights ww{gpu.upload(weights), gpu.upload(wscales)};
    auto *source = gpu.upload(payload);
    auto *embed = gpu.alloc<uint16_t>(plane);
    auto *operand = gpu.alloc<uint16_t>(plane);
    auto *operand_scale = gpu.alloc<uint8_t>(plane / 32);
    auto *y_stock = gpu.alloc<float>(size_t(kEngramChunkRows) * n);
    auto *y_operand = gpu.alloc<float>(size_t(kEngramChunkRows) * n);
    auto project_stock = [&](unsigned rows) {
        CHECK(hm_fp8_ue8m0_gemm_wmma_bf16(ctx, reinterpret_cast<const hm_bf16 *>(embed), ww,
                                          y_stock, HM_FP32, rows, n, k) == HM_OK);
    };
    auto project_operand = [&](unsigned rows) {
        CHECK(hm_engram_operand_projection(ctx, reinterpret_cast<const hm_bf16 *>(operand),
                                           operand_scale, ww, y_operand, rows) == HM_OK);
    };
    auto same = [&](const char *what, unsigned rows) {
        auto want = gpu.download(y_stock, size_t(rows) * n);
        auto got = gpu.download(y_operand, size_t(rows) * n);
        for (size_t i = 0; i < want.size(); ++i) {
            if (__builtin_bit_cast(uint32_t, got[i]) == __builtin_bit_cast(uint32_t, want[i]))
                continue;
            std::fprintf(stderr, "%s rows=%u: row %zu col %zu stock %08x operand %08x\n", what,
                         rows, i / n, i % n, __builtin_bit_cast(uint32_t, want[i]),
                         __builtin_bit_cast(uint32_t, got[i]));
            CHECK(false);
        }
    };

    for (unsigned rows : {1u, 2u, 16u, 17u, 32u, 33u, 64u, 65u, 100u, 256u}) {
        // Poisoned padding: a masked tile must never read past the live rows,
        // and the stock path must never read the operand planes.
        CHECK(hipMemsetAsync(operand, 0xff, plane * 2, stream) == hipSuccess);
        CHECK(hipMemsetAsync(operand_scale, 0xff, plane / 32, stream) == hipSuccess);
        ops::dequant_engram_rows(source, embed, rows);
        project_stock(rows);
        CHECK(check_device_error(e) == HM_ENGINE_OK);
        // The operand path must not read the stock plane either.
        CHECK(hipMemsetAsync(embed, 0xff, plane * 2, stream) == hipSuccess);
        ops::dequant_engram_operand_rows(source, operand, operand_scale, rows);
        project_operand(rows);
        CHECK(check_device_error(e) == HM_ENGINE_OK);
        same("projection", rows);
        auto untouched = gpu.download(embed, size_t(rows) * k);
        CHECK(std::all_of(untouched.begin(), untouched.end(),
                          [](uint16_t v) { return v == 0xffffu; }));
    }

    // Guarded producer branch: a live ticket selects decode->engram and must
    // match the direct payload; a stale one must reject on both paths and leave
    // a plane that projects exactly like the stock zero row.
    {
        constexpr unsigned rows = 17;
        DecodeState d(0, rows);
        d.engram[0] = source;
        auto *decode = gpu.alloc<DecodeState>(1);
        auto *guard = gpu.upload(std::vector<uint64_t>{1});
        CHECK(hipMemcpy(decode, &d, sizeof(d), hipMemcpyHostToDevice) == hipSuccess);
        ops::dequant_engram_rows(nullptr, embed, rows, decode, 0, guard);
        ops::dequant_engram_operand_rows(nullptr, operand, operand_scale, rows, decode, 0, guard);
        project_stock(rows);
        project_operand(rows);
        CHECK(check_device_error(e) == HM_ENGINE_OK);
        same("guarded projection", rows);

        CHECK(hipMemsetAsync(guard, 0, sizeof(uint64_t), stream) == hipSuccess);
        ops::dequant_engram_rows(nullptr, embed, rows, decode, 0, guard);
        CHECK(check_device_error(e) == HM_ENGINE_E_HIP);
        clear_device_error(e);
        ops::dequant_engram_operand_rows(nullptr, operand, operand_scale, rows, decode, 0, guard);
        CHECK(check_device_error(e) == HM_ENGINE_E_HIP);
        clear_device_error(e);
        auto codes = gpu.download(operand, size_t(rows) * k);
        auto scales = gpu.download(operand_scale, size_t(rows) * (k / 32));
        CHECK(std::all_of(codes.begin(), codes.end(), [](uint16_t v) { return v == 0; }));
        // activation_scale(1e-4f) is 2^-22, biased exponent 105: the scale a
        // zero strip produces in the stock path.
        CHECK(std::all_of(scales.begin(), scales.end(), [](uint8_t b) { return b == 105; }));
        project_stock(rows);
        project_operand(rows);
        CHECK(check_device_error(e) == HM_ENGINE_OK);
        same("rejected plane", rows);
    }

    // A nonfinite activation must fail closed on both paths: the stock
    // projection rejects while quantizing, the operand producer while rounding.
    // Outputs after a reject are undefined, so only status is compared.
    {
        std::vector<uint8_t> bad(8 * HM_ENGRAM_ROW_SLOT_BYTES);
        for (size_t s = 0; s < 8; ++s)
            engram_operand_slot(bad.data() + s * HM_ENGRAM_ROW_SLOT_BYTES, s, 0);
        bad[5] = 0x7f;                              // FP8 NaN magnitude
        bad[HM_ENGRAM_ROW_SLOT_BYTES] = 0x7e;       // 448 ...
        bad[HM_ENGRAM_ROW_SLOT_BYTES + 256] = 254;  // ... times 2^127 is inf
        auto *poison = gpu.upload(bad);
        ops::dequant_engram_rows(poison, embed, 1);
        project_stock(1);
        CHECK(check_device_error(e) == HM_ENGINE_E_HIP);
        clear_device_error(e);
        ops::dequant_engram_operand_rows(poison, operand, operand_scale, 1);
        project_operand(1);
        CHECK(check_device_error(e) == HM_ENGINE_E_HIP);
        clear_device_error(e);
    }

    // Status path: the operand projection is bounded by the Engram chunk.
    CHECK(hm_engram_operand_projection(ctx, reinterpret_cast<const hm_bf16 *>(operand),
                                       operand_scale, ww, y_operand, 0) == HM_INVALID_ARGUMENT);
    CHECK(hm_engram_operand_projection(ctx, reinterpret_cast<const hm_bf16 *>(operand),
                                       operand_scale, ww, y_operand,
                                       kEngramChunkRows + 1) == HM_INVALID_ARGUMENT);
    CHECK(check_device_error(e) == HM_ENGINE_OK);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
}
