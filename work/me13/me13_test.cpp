// ME13 driver.  Includes the core translation unit and runs the pre-registered
// parity battery, negative controls and native-scale accounting.
#include "hmnl_uniform_host.cpp"

#include <algorithm>

static const int kScaleLo = 118, kScaleHi = 136;   // ws in [2^-9, 2^9]

static void hdr(const char* s) { std::printf("\n== %s ==\n", s); }
static long count_nonfinite(const std::vector<float>& y) {
    long n = 0;
    for (float v : y) if ((bits_of(v) & 0x7fffffffu) >= 0x7f800000u) ++n;
    return n;
}
static long count_nonzero(const std::vector<float>& y) {
    long n = 0;
    for (float v : y) if ((bits_of(v) & 0x7fffffffu) != 0u) ++n;
    return n;
}

// Hand-built record that drives all four accumulator chains of group 0 to -0.0
// through a live tiny input (|x| = 2^-149, w = +0.5 -> exact -2^-150 -> RNE -0.0),
// then places a dead lane whose weight is +1.0 (reading it flips -0 -> +0) and
// dead lanes whose weight is -0.5 (reading them preserves -0).  This is the
// sharpest construction available for the preserve_zero question.
static void build_negzero_case(Rec& r) {
    Geo g; g.set(64, 8, 256);
    r.alloc(g);
    for (size_t i = 0; i < r.lay.size(); ++i) r.lay[i] = 0u;
    for (int grp = 0; grp < g.G; ++grp) {
        for (size_t n = 0; n < g.ss; ++n) r.scale_at(int(n), grp) = 127u;
        r.asc[size_t(grp)] = 1.0f;
        r.masks[size_t(grp)] = 0u;
        for (unsigned j = 0; j < 32u; ++j) r.act[size_t(grp) * 32u + j] = 0.0f;
        for (unsigned j = 0; j < 32u; ++j) {
            uint8_t nib = 9u;                                        // w = -0.5, keeps -0
            if (j == 0u || j == 2u || j == 4u || j == 6u) nib = 1u;  // live, w = +0.5
            if (j == 8u || j == 10u || j == 12u || j == 14u) nib = 2u; // dead, w = +1.0, flips
            r.nibbyte_at(grp, int(j), 0) = uint8_t(nib | (nib << 4));
            r.nibbyte_at(grp, int(j), 1) = uint8_t(nib | (nib << 4));
        }
    }
    r.masks[0] = 0x00000055u;                     // j = 0,2,4,6 live
    for (unsigned j : {0u, 2u, 4u, 6u})
        r.act[j] = f32_of(0x80000001u);           // -2^-149
}

int main() {
    std::printf("ME13 host test: intra-kernel sparse/dense choice, native HMNL v1 whole-expert record\n");
    std::printf("no device, no weights, one core; FP32 tree pinned to Q/e224/w2.hip\n");

    // ---------------------------------------------------------------- 1
    hdr("1. native whole-expert geometry and exposed bytes (no run)");
    {
        Geo g; g.set(1536, 224, 7168);
        std::printf("  N=%d K_live=%d G=%d\n", g.N, g.K_live, g.G);
        std::printf("  ss=%zu cs=%zu stride=%zu record_bytes=%zu tiles(grid.x)=%d\n",
                    g.ss, g.cs, g.stride, g.rec_bytes, g.tiles);
        std::printf("  nibble bytes %zu + scale bytes %zu = payload %zu\n",
                    g.nib_bytes(), g.scl_bytes(), g.nib_bytes() + g.scl_bytes());
        expect(g.rec_bytes == 5849216u, "record_bytes == 5,849,216");
        expect(g.nib_bytes() + g.scl_bytes() == 5849088u, "payload == 5,849,088");
        expect(g.nib_bytes() == 5505024u && g.scl_bytes() == 344064u, "nibbles/scales split");
        expect(g.tiles == 24, "grid.x == 24 at w2.hip geometry");
        const uint64_t mask_b = uint64_t(g.G) * 4u, act_b = uint64_t(g.G) * 32u * 4u;
        const uint64_t floor_b = mask_b + act_b + g.scl_bytes();
        std::printf("  mask %llu B, act %llu B, scales %llu B\n",
                    (unsigned long long)mask_b, (unsigned long long)act_b,
                    (unsigned long long)g.scl_bytes());
        std::printf("  irreducible read floor at live fraction 0: %llu B\n",
                    (unsigned long long)floor_b);
        std::printf("  max traffic reduction at L=0: %.4f%%\n",
                    100.0 * (1.0 - double(floor_b) / double(g.nib_bytes() + g.scl_bytes())));
        expect(floor_b == 373632u, "read floor == 373,632 B");
        std::printf("  dense.hip geometry would be grid.x=ceil(N/128)=%d, 4 rows/lane, 16-bit loads\n",
                    (g.N + 127) / 128);
        expect((g.N + 127) / 128 == 12, "dense.hip grid.x == 12 (half the blocks)");
    }

    // ---------------------------------------------------------------- 2
    hdr("2. dispatch guard: only a native routed MXFP4 whole-expert record");
    {
        struct Case { const char* name; int kind, N, G, K; uint32_t want; };
        const Case cs[] = {
            {"native routed MXFP4 N=1536 G=224 K=7168", 0, 1536, 224, 7168, D_OK},
            {"K-shard G=75 K=2400 (bench geometry)",   0, 1536,  75, 2400, D_REFUSE_GEOMETRY},
            {"shared / dense BF16 record",             1, 5632, 224, 7168, D_REFUSE_KIND},
            {"K_live off by one",                      0, 1536, 224, 7167, D_REFUSE_KLIVE},
        };
        for (const Case& c : cs) {
            const Dispatch d = dispatch_guard(c.kind, c.N, c.G, c.K, 1536, 224, 7168);
            std::printf("  %-42s -> %u (%s)\n", c.name, d.code, d.why);
            expect(d.code == c.want, c.name);
        }
    }

    // ---------------------------------------------------------------- 3
    hdr("3. parity battery, small geometry N=256 K=256 G=8 (8 mask x 5 value families)");
    {
        Geo g; g.set(256, 8, 256);
        Rec r; r.alloc(g);
        int combos = 0, parity_fail = 0, flag_fail = 0;
        long negzero_y = 0, nonfinite_y = 0, nonzero_y = 0, jskip_total = 0;
        for (int fam = 0; fam < MF_COUNT; ++fam) {
            for (int vk = 0; vk < VK_COUNT; ++vk) {
                fill_record(r, 1000u + uint64_t(fam * 16 + vk), kScaleLo, kScaleHi, true);
                build_masks(r, fam, vk, 7000u + uint64_t(fam * 16 + vk));
                Count cS, cD, cU;
                std::vector<float> yS, yD, yU;
                const uint32_t bS = run_arm(r, M_SKIP | M_KEEP_MASK | M_PRESERVE0, yS, cS);
                const uint32_t bD = run_arm(r, M_KEEP_MASK, yD, cD);
                const uint32_t bU = run_uniform(r, 0.5, yU, cU);
                combos++;
                jskip_total += long(cS.j_skipped);
                if (!same_bits(yS, yD) || bS != bD) parity_fail++;
                if (!same_bits(yU, yS) || bU != bS) flag_fail++;
                for (float v : yS) if (bits_of(v) == 0x80000000u) negzero_y++;
                nonfinite_y += count_nonfinite(yS);
                nonzero_y += count_nonzero(yS);
            }
        }
        std::printf("  combos=%d  sparse==dense failures=%d  uniform==sparse failures=%d\n",
                    combos, parity_fail, flag_fail);
        std::printf("  j skipped by the sparse arm over the battery: %ld\n", jskip_total);
        std::printf("  y values: nonzero=%ld  nonfinite=%ld  negative-zero=%ld\n",
                    nonzero_y, nonfinite_y, negzero_y);
        expect(parity_fail == 0, "sparse arm is bit-identical to the dense arm");
        expect(flag_fail == 0, "record-uniform arm is bit-identical to the sparse arm");
        expect(jskip_total > 0, "sparse arm actually skipped work (control is exercised)");
        expect(nonzero_y * 2 > long(combos) * 256, "battery is non-vacuous (most outputs nonzero)");
        expect(nonfinite_y == 0, "battery outputs are finite (no overflow masking parity)");
        expect(negzero_y == 0, "no output is ever -0.0 (sum can never reach -0.0)");
    }

    // ---------------------------------------------------------------- 4
    hdr("4. record-uniform branch is safe at every threshold");
    {
        Geo g; g.set(256, 8, 256);
        Rec r; r.alloc(g);
        fill_record(r, 4242u, kScaleLo, kScaleHi, true);
        build_masks(r, MF_HALF_IID, VK_NORMAL, 99u);
        Count c0; std::vector<float> yRef, y;
        const uint32_t bRef = run_arm(r, M_SKIP | M_KEEP_MASK | M_PRESERVE0, yRef, c0);
        const double T[] = {0.0, 0.25, 0.5, 0.75, 1.0, 1.01};
        int bad = 0;
        for (double t : T) {
            Count c; Decision d;
            const uint32_t b = run_uniform(r, t, y, c, &d);
            const bool ok = same_bits(y, yRef) && b == bRef;
            std::printf("  T=%.2f  A=%u/%u  arm=%-5s  %s\n", t, d.A, d.live_max,
                        d.dense ? "dense" : "sparse", ok ? "bit-identical" : "DIFFERS");
            if (!ok) bad++;
        }
        expect(bad == 0, "every threshold yields the same bits and flags");
    }

    // ---------------------------------------------------------------- 5
    hdr("5. pre-registered negative controls and positive controls");
    {
        // --- PC1: the harness must be able to see a changed association.
        {
            Geo g; g.set(256, 8, 256);
            Rec p; p.alloc(g);
            fill_record(p, 606u, kScaleLo, kScaleHi, true);
            build_masks(p, MF_HALF_IID, VK_NORMAL, 707u);
            std::vector<float> yA, yB;
            Count ca, cb;
            run_arm(p, M_SKIP | M_KEEP_MASK | M_PRESERVE0, yA, ca);
            run_arm(p, M_SKIP | M_KEEP_MASK | M_PRESERVE0 | M_BAD_TREE, yB, cb);
            std::printf("  PC1 wrong finish association, first differing row: %ld (nonzero y=%ld)\n",
                        first_diff(yA, yB), count_nonzero(yA));
            expect(first_diff(yA, yB) >= 0, "PC1 wrong association IS detected");
        }

        // --- NC1 / NC4 on the targeted -0.0 accumulator construction.
        Rec r; build_negzero_case(r);
        std::vector<float> yS, yN, yT;
        Count c1, c2, c4;
        const uint32_t bS = run_arm(r, M_SKIP | M_KEEP_MASK | M_PRESERVE0, yS, c1);
        const uint32_t bN = run_arm(r, M_SKIP | M_KEEP_MASK, yN, c2);   // NC1 no preserve_zero
        const uint32_t bT = run_arm(r, M_SKIP | M_KEEP_MASK | M_PRESERVE0 | M_DROP_TERM, yT, c4);
        std::printf("  targeted -0.0 case: j skipped with guard=%llu, without=%llu, "
                    "flags %u/%u/%u\n",
                    (unsigned long long)c1.j_skipped, (unsigned long long)c2.j_skipped,
                    bS, bN, bT);
        std::printf("  NC1 no-preserve_zero first differing row: %ld\n", first_diff(yS, yN));
        std::printf("  NC4 drop-dead-term    first differing row: %ld\n", first_diff(yS, yT));
        expect(c2.j_skipped > c1.j_skipped, "NC1 really skipped more (control is live)");
        expect(first_diff(yS, yN) < 0, "NC1 no-preserve_zero changes no output bit");
        expect(first_diff(yS, yT) < 0, "NC4 dropping the dead +0 term changes no output bit");

        // --- NC2: weakened activity check changes the output, not just the flag.
        Geo g; g.set(256, 8, 256);
        Rec q; q.alloc(g);
        fill_record(q, 31337u, kScaleLo, kScaleHi, false);
        build_masks(q, MF_HALF_IID, VK_NORMAL, 5150u);
        q.masks[0] &= ~(1u << 5);
        q.act[0u * 32u + 5u] = 1.0f;             // nonzero on a mask-dead lane
        std::vector<float> a, b, c;
        Count ca, cb, cc;
        const uint32_t bs = run_arm(q, M_SKIP | M_KEEP_MASK | M_PRESERVE0, a, ca);
        const uint32_t bk = run_arm(q, M_KEEP_MASK, b, cb);
        const uint32_t bn = run_arm(q, 0u, c, cc);  // dense.hip contract: no mask at all
        std::printf("  nonzero on a mask-dead lane: sparse flag=%u  dense_keep=%u  dense.hip=%u\n",
                    bs, bk, bn);
        std::printf("    bits sparse vs dense_keep differ at row %ld; sparse vs dense.hip at %ld\n",
                    first_diff(a, b), first_diff(a, c));
        expect((bs & E_ACTIVITY) != 0u, "sparse arm flags the violation");
        expect((bk & E_ACTIVITY) != 0u, "mask-retaining dense arm flags the violation");
        expect((bn & E_ACTIVITY) == 0u, "NC2 dense.hip contract does NOT flag it");
        expect(first_diff(a, b) >= 0, "the violation changes bits in a mask-retaining dense arm");
        expect(first_diff(a, c) >= 0, "the violation changes bits in the dense.hip arm");

        // --- NC3: scale validation dropped for a fully dead group.
        Rec s2; s2.alloc(g);
        fill_record(s2, 808u, kScaleLo, kScaleHi, false);
        build_masks(s2, MF_HALF_IID, VK_NORMAL, 606u);
        s2.masks[3] = 0u;
        for (unsigned j = 0; j < 32u; ++j) s2.act[3u * 32u + j] = 0.0f;
        s2.scale_at(0, 3) = 255u;                // illegal scale byte inside a dead group
        std::vector<float> d1, d2;
        Count e1, e2;
        const uint32_t f1 = run_arm(s2, M_SKIP | M_KEEP_MASK | M_PRESERVE0, d1, e1);
        const uint32_t f2 = run_arm(s2, M_SKIP | M_KEEP_MASK | M_PRESERVE0 | M_SKIP_DEAD_G, d2, e2);
        std::printf("  scale 255 in a fully dead group: kept=%u  skipped=%u  groups_skipped=%llu\n",
                    f1, f2, (unsigned long long)e2.groups_skipped);
        expect((f1 & E_SCALE) != 0u, "scale 255 in a dead group is detected");
        expect((f2 & E_SCALE) == 0u, "NC3 skipping the dead group loses the scale error");
        expect(e2.groups_skipped > 0, "NC3 really skipped groups (control is live)");

        // --- overflow: the result flag must agree across arms.
        Rec o; o.alloc(g);
        fill_record(o, 1717u, 200, 252, false);
        build_masks(o, MF_FULL, VK_WIDE_RANGE, 818u);
        std::vector<float> y1, y2, y3;
        Count k1, k2, k3;
        const uint32_t g1 = run_arm(o, M_SKIP | M_KEEP_MASK | M_PRESERVE0, y1, k1);
        const uint32_t g2 = run_arm(o, M_KEEP_MASK, y2, k2);
        const uint32_t g3 = run_uniform(o, 0.5, y3, k3);
        std::printf("  overflow record: flags %u/%u/%u  nonfinite y=%ld/%ld/%ld\n",
                    g1, g2, g3, count_nonfinite(y1), count_nonfinite(y2), count_nonfinite(y3));
        expect(count_nonfinite(y1) > 0, "overflow record really overflows (control is live)");
        expect(g1 == g2 && g1 == g3, "overflow flags agree across all three arms");
        expect(same_bits(y1, y2) && same_bits(y1, y3), "overflow bits agree across all three arms");
    }

    // ---------------------------------------------------------------- 6
    hdr("6. tail and partial-last-group geometry N=130 K_live=255 G=8");
    {
        Geo g; g.set(130, 8, 255);
        Rec r; r.alloc(g);
        fill_record(r, 2718u, kScaleLo, kScaleHi, true);
        build_masks(r, MF_HALF_IID, VK_NORMAL, 314u);
        // last group has used = 31: clear bit 31 in both the mask and the act.
        r.masks[size_t(g.G - 1)] &= 0x7fffffffu;
        r.act[size_t(g.G - 1) * 32u + 31u] = 0.0f;
        std::vector<float> yS, yD, yU;
        Count cS, cD, cU;
        const uint32_t bS = run_arm(r, M_SKIP | M_KEEP_MASK | M_PRESERVE0, yS, cS);
        const uint32_t bD = run_arm(r, M_KEEP_MASK, yD, cD);
        const uint32_t bU = run_uniform(r, 0.5, yU, cU);
        std::printf("  ss=%zu cs=%zu tiles=%d last-group used=%d\n", g.ss, g.cs, g.tiles,
                    g.K_live - 32 * (g.G - 1));
        std::printf("  flags sparse=%u dense=%u uniform=%u  first diff sparse/dense=%ld "
                    "uniform/sparse=%ld  nonzero y=%ld\n",
                    bS, bD, bU, first_diff(yS, yD), first_diff(yU, yS), count_nonzero(yS));
        expect(same_bits(yS, yD) && bS == bD, "tail geometry: sparse == dense");
        expect(same_bits(yU, yS) && bU == bS, "tail geometry: uniform == sparse");
        expect(g.ss >= 192u && g.cs >= 66u, "padding covers the last tile and the odd row");
    }

    // ---------------------------------------------------------------- 7
    hdr("7. native scale N=1536 K=7168 G=224: parity and exposed-byte accounting");
    {
        Geo g; g.set(1536, 224, 7168);
        Rec r; r.alloc(g);
        const int fams[2] = {MF_FULL, MF_HALF_IID};
        for (int fi = 0; fi < 2; ++fi) {
            fill_record(r, 9000u + uint64_t(fi), kScaleLo, kScaleHi, true);
            build_masks(r, fams[fi], VK_NORMAL, 1234u + uint64_t(fi));
            std::vector<float> yS, yD, yU;
            Count cS, cD, cU; Decision d;
            const uint32_t bS = run_arm(r, M_SKIP | M_KEEP_MASK | M_PRESERVE0, yS, cS);
            const uint32_t bD = run_arm(r, M_KEEP_MASK, yD, cD);
            const uint32_t bU = run_uniform(r, 0.5, yU, cU, &d);
            std::printf("  mask family %-16s A=%u/%u (live %.4f)  nonzero y=%ld nonfinite=%ld\n",
                        mask_name(fams[fi]), d.A, d.live_max,
                        double(d.A) / double(d.live_max), count_nonzero(yS), count_nonfinite(yS));
            std::printf("    nibble loads  sparse=%llu dense=%llu\n",
                        (unsigned long long)cS.nib_loads, (unsigned long long)cD.nib_loads);
            std::printf("    scale  loads  sparse=%llu dense=%llu\n",
                        (unsigned long long)cS.scale_loads, (unsigned long long)cD.scale_loads);
            std::printf("    mask   loads  sparse=%llu dense=%llu decision=%llu\n",
                        (unsigned long long)cS.mask_loads, (unsigned long long)cD.mask_loads,
                        (unsigned long long)cU.dec_mask_loads);
            std::printf("    logical bytes sparse=%llu dense=%llu uniform=%llu\n",
                        (unsigned long long)cS.logical_bytes(),
                        (unsigned long long)cD.logical_bytes(),
                        (unsigned long long)cU.logical_bytes());
            std::printf("    payload bytes (nibble+scale) sparse=%llu dense=%llu\n",
                        (unsigned long long)(cS.nib_loads + cS.scale_loads * 2u),
                        (unsigned long long)(cD.nib_loads + cD.scale_loads * 2u));
            std::printf("    decision cost: %llu mask loads, %llu popcounts, %llu reduction adds, %llu barriers\n",
                        (unsigned long long)cU.dec_mask_loads, (unsigned long long)cU.popcounts,
                        (unsigned long long)cU.reduction_adds, (unsigned long long)cU.barriers);
            expect(same_bits(yS, yD) && bS == bD, "native scale: sparse == dense");
            expect(same_bits(yU, yS) && bU == bS, "native scale: uniform == sparse");
            expect(count_nonzero(yS) == 1536, "native scale: every output is nonzero (non-vacuous)");
            expect(count_nonfinite(yS) == 0, "native scale: no overflow masking parity");
            expect(cD.scale_loads == cS.scale_loads, "scale stream is never skipped by the sparse arm");
            expect(cD.nib_loads == 5505024u, "dense arm reads all 5,505,024 nibble bytes");
            expect(cD.scale_loads * 2u == 344064u, "dense arm reads all 344,064 scale bytes");
        }
        Count c; Decision d;
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t acc = 0;
        for (int i = 0; i < 2000; ++i) { d = decide_record_uniform(r, 0.5, c); acc += d.A; }
        const auto t1 = std::chrono::steady_clock::now();
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / 2000.0;
        std::printf("  decision pre-pass, host, one core: %.1f ns/call (acc %u)  [L3 host, NOT a device time]\n",
                    ns, acc);
        expect(d.A == acc / 2000u, "decision is deterministic");
    }

    std::printf("\n== summary ==\n");
    std::printf("failures: %d\n", g_fail);
    std::printf("ME13_HOST_%s\n", g_fail == 0 ? "OK" : "FAILED");
    return g_fail == 0 ? 0 : 1;
}
