# D193 — packed active-descriptor W2 traversal (E consumer prototype)

## Decision
Can one per-expert/per-step descriptor table replace A139's G=224 dense mask/asc/scale/act scan
on dead groups without bit drift, losing inactive validation, or disproportionate full growth?
Implement + count, then adopt if full growth small and sparse/empty win; else reject to E.

## Design (G<=224, 8 waves g mod 8, whole-expert order 0..223)
- Slot table = 128 B header (8 x 16 B wave headers) + packed uint32 mask entries (<=224*4=896 B).
  Wave header: `count:5 | dead_asc:1 | load_scale:1 | dead_activity:1 | off:9 | rsvd:15`,
  `bitmap (28b k=g/8)`, `hash (FNV over mask^k)`, `magic DESC1`.
- Prep scans raw masks full g=0..223 order, buckets by g mod 8 ascending k; dead groups validate
  `asc` power-of-two and all 32 activations == +-0 (A139 activity) once, record flags; writes
  header + entries (scratch 896 B/slot). Active groups keep consumer asc/tail/scale/act checks.
- Weight-scale 255 on dead+active validated once at record load (N*G bytes), flags table;
  active kernel still checks per-tile parity.
- Consumer per tile/wave: one 16 B header load, bitmap ctz -> k ascending -> entry mask 4 B,
  live asc/scale/act/weights identical A139; gap dead-group +0 canonicalization retained;
  header magic/offset/count/popcount/bitmap/hash/tail checked -> new desc bit16; stale/dup mutants.
- Peak pack memory: table U*1024 B (fixed 1024/slot) + prep scratch 896 B/worker + raw masks U*896.

## Hypothesis vs rival
Rival = A139 dense mask+asc+scale+act scan (per wave group: mask4B, asc4B, scale64B, 32x act4B).
Hypothesis: prep is O(G) once/slot (~1.9 KB payload + dead act/asc), traversal dead cost 0
(only 8 header req/tile), full adds <=8 header req/tile (~0.1%) and +128B/table mask copy.

## Test / counters
Host C++ mock-replay of real .hip consumer vs independent A139 dense stage, 4 flush modes,
patterns empty/paired/scattered/full/50%-zeros x U=1,2,4,8; N=1536/G=224 production + tails
N=1,17,65,N1536; tiny negative/subnormal + dead-gap; scales0..254, dead255 load reject,
dead asc/act invalid, preserve-zero. Mutation tests: stale mask (consumer hash), stale
bitmap/mask coherent (validator), duplicate/alias wave offset (consumer hash/validator),
off-tail/dead act/scale flags. Negative control: remove gap fadd / load-flag.
Ledger: prep bytes/ops/scratch; per-step + load; issued 32B sectors/128B lines and cold unique
sectors/lines by category vs A139 for each U/pattern.

## Disproof
Reject to E if full table+prep overhead > ~5% metadata requests/bytes or any bit/status drift;
if bit-exact >3% growth, keep only for low-active threshold or reject when active>threshold.
