# PLAN d197 — cheaper fork state path for one fork, two children

Assignment D197, core 5, work dir `work/d197` (this worktree only). Inputs: V =
`review/reference-v8/kernels`, Q/ma13 = `review/cycle/compare-v1/ma13`. Dev CPU only, one
[Local workflow details omitted.]
edit to V or to worktree source. Read source; never execute upstream code.

## 1. Decision this study serves

For ONE fork into TWO children, can the speculative state path be made exact and
distinctly cheaper than V's row-indexed contiguous journal/rollback by journaling only the
sibling-private suffix, keeping the common prefix immutable, and promoting exactly one
child's state by position? The study answers with exact state equality against a serial
reference and with counted bytes/copies/launches. No elapsed speed is claimed.

## 2. Actual V state path (source-grounded)

V geometry, read from `runtime_internal.hpp` / `halomesh_kernels.h`:
- `kLayers=40`, `kWindow=128`, `kWindowBytes=528` (`HM_WINDOW_BYTES`), `kSpecBatchRows=576`,
  `kSpecMaxDrafts=512`, `kSpecMaxRows=513`, `kSpecSlots=256`, `kKVDim=512`,
  `kSpecCompMaxRows=576`, `kPageTableStride=8192`, `HM_PAGE_TOKENS=128`,
  `HM_CONTEXT_MAX=1048576`.
- Ring per slot: `kSpecSnapWinBytes = 40*128*528 = 2,703,360 B`, layout
  `[slot][layer][window pos][528]`; position offset
  `((slot*40 + layer)*128 + pos%128)*528`.
- Journal in `e.spec_snap`: `kJournalBytes = 40*576*528 = 12,165,120 B`, layout
  `[layer][kSpecBatchRows][528]`; offset `(layer*576 + row)*528`.
  `kSpecSnapCompBytes = 3*4*512*4 = 24,576 B`; per-slot snapshot at
  `kJournalBytes + slot_index*24,576`; `kSpecSnapCompSaveOff =
  align256(12,165,120 + 256*24,576) = 18,456,576 B`;
  `spec_comp_save_kv/gate(cidx)` row buffers at
  `18,456,576 + cidx*576*512*4` (kv) and `18,456,576 + (3+cidx)*576*512*4` (gate);
  `kSpecSnapBytes = 18,456,576 + 3*2*576*512*4 = 25,534,464 B` (`workspace.cpp:141`).
- Compressor state: 3 compressors (KV source layers 2, 8, 14 with `compress_ratio=2`;
  layer 20 is ratio 1; layers 0,1 ratio 0). Per slot `[3][2 parity][2 kv/gate][512]`
  floats = 24,576 B. `k_compress_step` updates state only from the last `min(rows,2)`
  rows, into parity `((start_pos+r)&1)*kKVDim` (`runtime_ops.hip:812-846`).
- Pages: logical page 128 tokens; 113,920 B page = 320 records, latent at `i*288`, key at
  `92160 + i*68` (asserted in `hip/pages.hpp:11-12`). Half-rate sources 0..2 use record
  `64*source + (group%64)` (completed on odd positions); full-rate source 3 (layer 20)
  uses `192 + pos%128` (`hip/pages.hpp:81-90`, `hip/cache.hip:46-64`).
- V current step path: snapshot `SpecPages(pages,p0,rows)` with **row** span and
  `comp_state` copy (`forward.cpp:2837-2852`); row-indexed journal saves in
  `k_multi_kv`/`k_decode_update`/`k_window_temp` (`runtime_ops.hip:1216-1223, 1446-1460,
  976-989`); `spec_comp_save` saves raw kv/gate for all rows (`forward.cpp:1197-1215`);
  rollback `window_restore_span` restores a contiguous row suffix using
  `pos=p0+row_start+j` clamped by `journal_restore_count(rejected)=min(rejected,128)`
  (`forward.cpp:3244-3282`, `runtime_ops.hip:999-1009`), copies comp_state snapshot back
  and replays saved rows through `compression_step` (3 launches when valid_rows>0),
  releases pages beyond `(p0+valid_rows-1)/kWindow` and issues `store_u32` per page in
  the range. `spec_valid_rows` floors at 1 (`runtime_internal.hpp:1671-1676`);
  `SpecPages` row-span over-counts and can read past the table (ma13 G6, D10).

## 3. Fork model — one fork, two children

Rows are a tree with a common trunk of `T = C+1` rows at depths `0..C` (positions
`p0..p0+C`, tokens shared by both children and parent root), then ONE fork at depth C with
two child chains of `S` sibling-private rows each at depths `C+1..C+S` (same positions
`p0+C+1..p0+C+S`, different tokens/KV per child). Row count `R = 1+C+2S <= kSpecBatchRows`.
Row order is BFS: trunk rows, then `(A_j, B_j)` per depth. The committed winner path is a
contiguous **position** prefix `[p0, p0+kept)` in winner-space but scattered in **row**
space (winner B rows are odd row offsets, winner A even).

## 4. New state path to build

- **Journal only sibling-private suffix**: during fork evaluation write only the sibling
  rows to the ring; defer trunk writes to promotion. Before the first write to each
  touched ring slot, save pre-step bytes once at the actual V journal offset
  `(layer*576 + jrow)*528` (slot-indexed first-touch; at most `min(S,128)` entries).
  Common trunk is never journaled and never written before commitment.
- **Private compressed state**: common `comp_state` is untouched during evaluation. Each
  child's suffix state is computed privately from the last row of each parity (proven
  equivalent to `k_compress_step` for rows>=2 and 1-row boundary), written to reused fork
  scratch in the freed `spec_comp_save` region. No per-row `spec_comp_save`, no snapshot
  copy, no replay launches. Promotion writes only the touched parity slices of the
  committed path into `comp_state`.
- **Private compressed page records**: allocate pages for the position span
  `[p0, p0+C+S]` once; snapshot only those page-table entries (position-span, fixed
  `SpecPages`). Before first sibling write to a compressed record (356 B = 288 latent + 68
  key) journal the pre-step record bytes once; write both children's suffix records;
  promotion writes committed trunk records + winner committed suffix records, restores
  uncommitted suffix records, releases only newly allocated pages with no committed token,
  and issues `store_u32` only for changed pages.
- **Promote exactly one child, never overwrite common prefix**: slot-granular ring
  promotion writes each affected slot once: desired owner = latest committed position in
  `[p0, p0+kept)` mapping to that slot, else restore pre-step journal bytes. Prefix
  positions `< p0` are never targets; live prefix slots (`kept<=127`) and all common
  prefix page/record bytes stay untouched. Only winner tokens are appended to
  history/tokens/emitted/processed; `eng_hist` replay uses the committed position path.
  Cancellation / all-lost (`kept=0`) writes nothing and restores the parent state exactly.
- **Per-step lifetime**: `spec_snap` (25,534,464 B) and fork scratch are persistent engine
  workspace; ownership maps (saved ring slots, saved record keys, touched pages) are reset
  per step; stale bytes from prior steps are never read. Reuse is tested by running arms
  back-to-back over dirty workspace and by a negative control that keeps the stale map.

## 5. Comparator and reference

- **Serial reference**: clone parent, append the committed position path
  `[p0, p0+kept)` (trunk then winner suffix) with the same synthetic word generators and
  exact V rules (ring write, page allocation/records, comp_state parity update,
  eng_hist, tokens/history, EOS finish).
- **V contiguous baseline**: row-indexed journal saves at actual offsets for all R rows,
  row-span `SpecPages`/page allocation, `spec_comp_save` for all R rows, `window_restore_span`
  with V `pos=p0+row_start+j` and clamp 128, comp snapshot copy + 3 replays, row-prefix
  `valid_rows`, SpecPages rollback and per-page `store_u32` loop. Run both actual row-pos
  and a hypothetical abs-pos-corrected variant to isolate sibling-overwrite/journal
  failure from the G1 row=pos assumption.

## 6. Test matrix (CPU, synthetic u32/u64 words, real V offsets)

Cases at non-seam `p0=200`: `first_reject` (kept=T), `last_reject` (kept=T+S-1),
`full_accept` (kept=T+S), `eos_trunk` (EOS as last trunk token, kept=T),
`eos_suffix` (EOS first suffix token, kept=T+1), `trunk_mid_reject` (kept=1, C=1).
Page seams: `p0 in {120,126,127,128,255,256}` with near-seam outcomes. `cancellation`
and `all_lost` both `kept=0` through cancel vs verify-reject paths, including V's
`spec_valid_rows` floor=1 check. Both winners A and B in every case. Trunk-length sweep
`C in {0,1,2}` at fixed S=4 proves journal bytes depend on S only. Worst case `C=0,
S=127` (R=255, all 128 ring slots, ring wrap + page seam) full accept and all lost;
analytic worst case `S=287` (R=575). Every run asserts full state equality (ring bytes,
comp_state bytes, pages, page_table_dev, live page payload bytes, eng_hist, tokens,
history, processed, emitted, finished) and zero sibling leak.

## 7. Disproofs / negative controls (all must fail the broken path)

1. **Sibling overwrite**: V row-indexed journal on a fork writes sibling B after A at the
   same position; journal entry for B holds A's row bytes, not pre-step bytes; restore /
   winner-A promotion leaks B bytes. New position-indexed first-touch journal must be
   exact and its entry must equal pre-step bytes.
2. **Stale per-step reuse**: new path with saved-slot/record maps retained from a previous
   step must mismatch; reset maps exact.
3. **Common prefix overwrite**: new path with suffix offset ignoring `C` (restoring at
   `p0+j`) must mismatch at trunk slots; fixed path exact.
4. **Row-span pages / V continuous rollback**: SpecPages row-span over-count and
   table-edge OOB counted; V contiguous baseline mismatches on fork cases.

## 8. Cost accounting and evidence

Per case count: journal save/restore bytes, ring write bytes (eval/promotion/restore),
comp state path bytes (snapshot/save/replay vs private parity writes/promotion),
compressed record journal/write bytes, page snapshot bytes, page allocations/releases,
D2D copy count and bytes, kernel-launch count (ring restore/scatter, comp replay,
`store_u32`), pipeline launches, worst-case analytic bytes. Evidence level: L1 math +
L2 simulation + L3 host prototype only; no device timing, no speed claim, no engine edits.
Next consumer: coordinator A / engine state-path implementer. Fallback: V unchanged.

## 9. Implementation notes (recorded after the run)

- Measured worst-case was extended from the planned S=287 analytic bound to actual CPU runs at
  S=287 (R=575 = kSpecBatchRows-1), both winners, first/full/all-lost, alongside S=127.
- The sibling-overwrite control uses the abs-position-corrected V variant to isolate the
  row-indexed journal defect from V's row=position assumption; the unmodified row-pos variant is
  also run on every matrix state (it agrees only where the rejected suffix sits in a released
  page and the kept rows are a trunk prefix: 2/40 states).
- Verified: 31/31 checks pass, 40/40 matrix states exact for the new path, 12 worst-case runs
  exact, exit 0, ~2.1 s wall on dev CPU, no device timing.
