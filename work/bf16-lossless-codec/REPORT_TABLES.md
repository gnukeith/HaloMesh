## Exhaustive Tier-0 proof

| test | auto diffs | forced-compressed diffs | forced bits/w |
|---|---:|---:|---:|
| BF12+CSR | 0 | 0 | 42.150 |
| ZP12+sparse | 0 | 0 | 14.031 |
| ZIP3+HBM3 | 0 | 0 | 19.305 |
| DF11-Huff | 0 | 0 | 16.180 |
| ZP12 all 240 bias/mode x 65536 | 0 | 0 | — |
| fail-closed header checks | 0 | 0 | — |

## Distribution benchmark (4M weights, 1024 x 4096 blocks)

| dist | codec | container | bits/w | ratio | raw blocks | zp line-zero % | outliers/escapes | enc ms | dec ms | diffs |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gauss_0.01 | BF12+CSR | BF12+CSR | 12.021 | 0.7513 | 0 | — | 681 | 10.2 | 5.0 | 0 |
| gauss_0.01 | ZP12+sparse | ZP12+sparse | 12.122 | 0.7577 | 4 | 97.91 | — | 57.6 | 2.4 | 0 |
| gauss_0.01 | ZIP3+HBM3 | ZIP3+HBM3 | 11.685 | 0.7303 | 0 | — | 88958 | 33.0 | 4.0 | 0 |
| gauss_0.01 | DF11-Huff | DF11-Huff | 10.733 | 0.6708 | 0 | — | — | 38.6 | 44.6 | 0 |
| gauss_0.02 | BF12+CSR | BF12+CSR | 12.021 | 0.7513 | 0 | — | 657 | 9.0 | 4.7 | 0 |
| gauss_0.02 | ZP12+sparse | ZP12+sparse | 12.112 | 0.7570 | 4 | 98.16 | — | 56.2 | 2.3 | 0 |
| gauss_0.02 | ZIP3+HBM3 | ZIP3+HBM3 | 11.686 | 0.7304 | 0 | — | 89167 | 32.4 | 4.1 | 0 |
| gauss_0.02 | DF11-Huff | DF11-Huff | 10.733 | 0.6708 | 0 | — | — | 39.1 | 45.3 | 0 |
| gauss_0.03 | BF12+CSR | BF12+CSR | 12.020 | 0.7512 | 0 | — | 555 | 9.4 | 4.7 | 0 |
| gauss_0.03 | ZP12+sparse | ZP12+sparse | 12.095 | 0.7559 | 4 | 98.61 | — | 56.7 | 2.2 | 0 |
| gauss_0.03 | ZIP3+HBM3 | ZIP3+HBM3 | 11.723 | 0.7327 | 0 | — | 108582 | 32.5 | 4.2 | 0 |
| gauss_0.03 | DF11-Huff | DF11-Huff | 10.719 | 0.6699 | 0 | — | — | 40.9 | 45.3 | 0 |
| gauss_0.05 | BF12+CSR | BF12+CSR | 12.020 | 0.7512 | 0 | — | 512 | 9.6 | 4.7 | 0 |
| gauss_0.05 | ZP12+sparse | ZP12+sparse | 12.095 | 0.7559 | 3 | 98.51 | — | 56.5 | 2.2 | 0 |
| gauss_0.05 | ZIP3+HBM3 | ZIP3+HBM3 | 11.740 | 0.7337 | 0 | — | 117432 | 32.8 | 4.3 | 0 |
| gauss_0.05 | DF11-Huff | DF11-Huff | 10.713 | 0.6696 | 0 | — | — | 39.1 | 44.8 | 0 |
| laplace_0.01 | BF12+CSR | BF12+CSR | 12.030 | 0.7518 | 0 | — | 1795 | 9.8 | 4.8 | 0 |
| laplace_0.01 | ZP12+sparse | ZP12+sparse | 12.346 | 0.7716 | 41 | 95.78 | — | 59.7 | 2.2 | 0 |
| laplace_0.01 | ZIP3+HBM3 | ZIP3+HBM3 | 11.885 | 0.7428 | 0 | — | 193451 | 35.8 | 4.9 | 0 |
| laplace_0.01 | DF11-Huff | DF11-Huff | 11.007 | 0.6879 | 0 | — | — | 42.0 | 44.7 | 0 |
| laplace_0.03 | BF12+CSR | BF12+CSR | 12.028 | 0.7517 | 0 | — | 1574 | 9.6 | 4.6 | 0 |
| laplace_0.03 | ZP12+sparse | ZP12+sparse | 12.316 | 0.7697 | 35 | 95.98 | — | 58.5 | 2.2 | 0 |
| laplace_0.03 | ZIP3+HBM3 | ZIP3+HBM3 | 11.899 | 0.7437 | 0 | — | 200677 | 35.2 | 5.0 | 0 |
| laplace_0.03 | DF11-Huff | DF11-Huff | 11.008 | 0.6880 | 0 | — | — | 42.0 | 45.1 | 0 |
| laplace_0.05 | BF12+CSR | BF12+CSR | 12.030 | 0.7519 | 0 | — | 1825 | 9.2 | 4.8 | 0 |
| laplace_0.05 | ZP12+sparse | ZP12+sparse | 12.374 | 0.7734 | 46 | 95.53 | — | 59.7 | 2.2 | 0 |
| laplace_0.05 | ZIP3+HBM3 | ZIP3+HBM3 | 11.953 | 0.7470 | 0 | — | 229042 | 35.4 | 5.2 | 0 |
| laplace_0.05 | DF11-Huff | DF11-Huff | 10.999 | 0.6874 | 0 | — | — | 42.9 | 44.9 | 0 |
| rowmix_gauss | BF12+CSR | BF12+CSR | 12.027 | 0.7517 | 0 | — | 1429 | 10.1 | 4.8 | 0 |
| rowmix_gauss | ZP12+sparse | ZP12+sparse | 12.186 | 0.7616 | 12 | 97.07 | — | 56.2 | 2.3 | 0 |
| rowmix_gauss | ZIP3+HBM3 | ZIP3+HBM3 | 11.873 | 0.7420 | 0 | — | 187060 | 33.6 | 4.9 | 0 |
| rowmix_gauss | DF11-Huff | DF11-Huff | 10.990 | 0.6869 | 0 | — | — | 41.8 | 44.1 | 0 |
| zero_infl_0.03 | BF12+CSR | BF12+CSR | 12.023 | 0.7514 | 0 | — | 894 | 10.7 | 4.7 | 0 |
| zero_infl_0.03 | ZP12+sparse | RAW64 | 16.000 | 1.0000 | 1024 | 0.00 | — | 81.1 | 0.2 | 0 |
| zero_infl_0.03 | ZIP3+HBM3 | ZIP3+HBM3 | 12.113 | 0.7571 | 0 | — | 313324 | 32.4 | 6.3 | 0 |
| zero_infl_0.03 | DF11-Huff | DF11-Huff | 10.887 | 0.6804 | 0 | — | — | 42.7 | 46.5 | 0 |
| uniform_finite | BF12+CSR | RAW64 | 16.000 | 1.0000 | 1024 | — | 3943623 | 7.0 | 0.2 | 0 |
| uniform_finite | ZP12+sparse | RAW64 | 16.000 | 1.0000 | 1024 | 0.00 | — | 31.4 | 0.2 | 0 |
| uniform_finite | ZIP3+HBM3 | RAW64 | 16.000 | 1.0000 | 1024 | — | 4078290 | 14.4 | 0.1 | 0 |
| uniform_finite | DF11-Huff | RAW64 | 16.000 | 1.0000 | 1024 | — | — | 123.5 | 0.1 | 0 |
| uniform_bits | BF12+CSR | RAW64 | 16.000 | 1.0000 | 1024 | — | 3944713 | 6.6 | 0.1 | 0 |
| uniform_bits | ZP12+sparse | RAW64 | 16.000 | 1.0000 | 1024 | 0.00 | — | 31.3 | 0.1 | 0 |
| uniform_bits | ZIP3+HBM3 | RAW64 | 16.000 | 1.0000 | 1024 | — | 4078665 | 17.3 | 0.1 | 0 |
| uniform_bits | DF11-Huff | RAW64 | 16.000 | 1.0000 | 1024 | — | — | 98.5 | 0.1 | 0 |
| all_zero | BF12+CSR | BF12+CSR | 12.016 | 0.7510 | 0 | — | 0 | 8.6 | 4.4 | 0 |
| all_zero | ZP12+sparse | RAW64 | 16.000 | 1.0000 | 1024 | 0.00 | — | 28.3 | 0.1 | 0 |
| all_zero | ZIP3+HBM3 | ZIP3+HBM3 | 11.516 | 0.7197 | 0 | — | 0 | 6.5 | 3.2 | 0 |
| all_zero | DF11-Huff | DF11-Huff | 8.141 | 0.5088 | 0 | — | — | 2.8 | 2.5 | 0 |

## Wave32 per-8-weight decode model (M=4 dot2)

| codec | LDG | VALU | LDS | dot2 | est VGPR/lane | divergence | notes |
|---|---:|---:|---:|---:|---:|---:|---|
| BF12+CSR | 2 | 46 | 0 | 16 | 48 | 0.0 | b64 sm + b32 nibbles; 2x RDNA LUT decode4 (~21 VALU/4w: 4-op spread, 2 perm, lop3, 2 perm, 2 shifts); CSR loop uniform per row |
| ZP12+sparse | 2 | 60 | 0 | 16 | 44 | 0.0 | b64 lo8 + b32 mid4; 4x unpack2_fast (~14 VALU/pair, 1 perm + fields + base add); hi4 b32 only on 2-5% nonzero 256w line, warp-uniform branch; full path ~+32 VALU/line |
| ZIP3+HBM3 | 2 | 84 | 0 | 16 | 46 | 0.5 | b64 sm + b32x3? planes 12B/lane/32blk = 3 b32 metadata per 32w=0.75/8w; packed.hpp unzip8_core ~30 VALU per 4w + escape perm/rank; rare per-lane hits |
| DF11-Huff | 2 | 56 | 16 | 16 | 52 | 1.0 | b64 sm + b128 bit buffer; 8x LUT ds_read_u16/b32 + length ds_read_u8 + funnelshift/bfe; variable code len loop/branch; worst branchy |

## Analytical 3x gfx1151 round projection

Assumptions: T_raw=58 ms/round, shared BF16 = 29.85 GB as stated (26.60 dense + 2.95 head = 29.55; +0.30 GB misc), aggregate 636 GB/s, ideal shared floor 46.93 ms, fixed 11.07 ms other. `T_ideal` = 58 - 46.93*(1-r); `T_amdahl` = 11.07 + 46.93*r. NOT measured GPU tok/s.

| codec | dist | bits/w | ratio | T_ideal ms | T_amdahl ms | tok/s @3 accepted | tok/s @4 accepted |
|---|---|---:|---:|---:|---:|---:|---:|
| BF12+CSR | gauss_0.03 | 12.020 | 0.7512 | 46.33 | 46.33 | 64.8 | 86.3 |
| ZP12+sparse | gauss_0.03 | 12.095 | 0.7559 | 46.54 | 46.54 | 64.5 | 85.9 |
| ZIP3+HBM3 | gauss_0.03 | 11.723 | 0.7327 | 45.45 | 45.45 | 66.0 | 88.0 |
| DF11-Huff | gauss_0.03 | 10.719 | 0.6699 | 42.51 | 42.51 | 70.6 | 94.1 |
| BF12+CSR | laplace_0.03 | 12.028 | 0.7517 | 46.35 | 46.35 | 64.7 | 86.3 |
| ZP12+sparse | laplace_0.03 | 12.316 | 0.7697 | 47.19 | 47.19 | 63.6 | 84.8 |
| ZIP3+HBM3 | laplace_0.03 | 11.899 | 0.7437 | 45.97 | 45.97 | 65.3 | 87.0 |
| DF11-Huff | laplace_0.03 | 11.008 | 0.6880 | 43.36 | 43.36 | 69.2 | 92.3 |
