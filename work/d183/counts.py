#!/usr/bin/env python3
"""D183 full-native (N=1536,G=224,K=7168,U=1) issue/byte/occupancy counts."""
import math

N, G, K, U = 1536, 224, 7168, 1
CU, SIMD = 40, 2  # gfx1151 top SKU; scale linearly for other CU counts
print(f"# N={N} G={G} K={K} U={U}; {CU} CU x {SIMD} SIMD32")
for name, tile, rows in (("dense4", 128, 4), ("dense2", 64, 2), ("sparse_fullmask", 64, 2)):
    blocks = math.ceil(N / tile)
    waves = blocks * 8
    wg = blocks * 8 * math.ceil(G / 8)  # wave-group iterations (G=8k here)
    wj = wg * 32
    nib_b = 2 * rows // 4  # bytes/lane per j: 4 rows=2B, 2 rows=1B
    nib_sector = math.ceil(32 * nib_b / 32)
    scale_b = 4 * rows // 4  # 4B word for4 rows, 2B for2
    scale_sector = math.ceil(32 * scale_b / 32)
    print(f"\n{name}: blocks={blocks} warps/launch={waves} wave-groups={wg} wave-j={wj}")
    print(f"  waveform LDG: nibble b{8*nib_b} {wj} ({nib_sector} sect each, {wj*nib_sector} sect, {wj*32*nib_b} B)")
    print(f"                scale  b{8*scale_b} {wg} ({scale_sector} sect each, {wg*scale_sector} sect, {wg*32*scale_b} B)")
    print(f"  act uniform wave-LDG {wj}, asc uniform {wg}; x checks {wj}")
    print(f"  FMAs wave={wj*rows} scalar={wj*rows*32}; decode row-j={wj*rows}")
    print(f"  post-group add/mul row-ops={wg*rows*6}; finish warps={N//32}")
    print(f"  LDS stage-write B={waves*rows*32*4} finish-read B={N*8*4} (8 reads/out)")
    print(f"  barrier/block={blocks}; total vector LDG if uniform act/asc not hoisted={wj+wg+wj+wg}")
    print(f"  if act/asc hoist scalar: vector LDG={wj+wg}, scalar LDG={wj+wg}")

print("\n# 32B-sector totals (weight body):")
nib_sec = N * G * 16 // 16 * 2  # bytes/32 = N*G*16/32= N*G/2
sc_sec = N * G // 32
print(f"  nibble sectors={N*G*16//32}, scale sectors={math.ceil(N/128)*128*G//32}, total={N*G*16//32 + math.ceil(N/128)*128*G//32}")

print("\n# occupancy, wave32 512 VGPR/SIMD (64KiB), granule8, block=8 waves=4/SIMD, max 32 waves/CU:")
for lo, hi, wsimd, blocks in ((1, 32, 16, 4), (33, 40, 12, 3), (41, 48, 10, 2),
                              (49, 56, 9, 2), (57, 64, 8, 2), (65, 96, 5, 1),
                              (97, 128, 4, 1)):
    print(f"  vgpr {lo:3d}..{hi:3d}: alloc={8*math.ceil(lo/8):3d} waves/SIMD={wsimd:2d} blocks/CU={blocks} warps/CU={blocks*8:2d} ({100*blocks*8/32:3.0f}%)")

def fmt(v):
    return f"{v:,}".replace(",", " ")

print("\n# gfx1151 40 CU / 80 SIMD, 1 wave-instr/cycle/SIMD issue floors (no stalls):")
for name, v, bcu, rows, wj, wg in (("dense4", 108, 1, 4, 86016, 2688),
                                   ("dense2<=40", 40, 3, 2, 172032, 5376),
                                   ("dense2<=64", 64, 2, 2, 172032, 5376),
                                   ("sparse36", 36, 3, 2, 172032, 5376)):
    fma_cyc = (wj * rows) / (CU * SIMD)
    nib = wj / (CU * SIMD)
    sc = wg / (CU * SIMD)
    print(f"  {name:11s} v={v:3d} blk/CU={bcu}: nibble-load issue {nib:.0f} cyc, "
          f"scale-load {sc:.0f} cyc, FMA {fma_cyc:.0f} cyc")
