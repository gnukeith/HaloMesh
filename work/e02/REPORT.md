# E02 REPORT — native MTP and drafting metadata-compatibility audit

[Local workflow details omitted.]
no writes to shared inputs, no package installs, no execution of upstream code, no listeners,
no weights read. Everything below is metadata: GGUF headers, safetensors headers/indexes,
config JSON, tokenizer metadata, and public primary sources.

Evidence level: this is L1 (metadata and source reasoning) plus an L3 executable checker. It
contains **no performance measurement of any kind** and makes no speed claim.

## 1. Bottom line

| Candidate | Native MTP in the artifact? | Usable under the HaloMesh exactness contract? |
| --- | --- | --- |
| DeepSeek-V4.1-Flash-1214 (stock) | **Yes** — 3 DSpark stages, block 5, markov 256, confidence head | **Yes, as a proposal source.** 37/37 native checks MATCH. Rejection-sampling acceptance is what preserves the target distribution; the head itself reuses live target state. |
| Mistral 5 Flash / NemoChonk Preview (stock consolidated) | **Yes** — 1 MTP layer repeated to depth 3, EAGLE-v2 style | **Yes, as a proposal source**, with two unresolved precision/indexing questions (§4.2, §4.3). 23/23 native checks MATCH. |
| Spellbreak NemoChonk-Flash-422B-A24B-uncensored | Yes, and the MTP tensors are **unmodified** | **No.** 208 of 77,432 tensors are edited in place (every trunk attention projection). The target is not native weights. |
| OBLITERATUS NemoChonk Flash GGUF | **No** — zero MTP tensors in 1,348 | **No**, on four independent grounds (§4.4). |

[Local workflow details omitted.]
(129,280 vs 262,144), head dim (512 vs 256), head count (64 vs 32), stage count (3 vs 1) and
tensor namespace. A DeepSeek head cannot propose tokens for a Mistral target at all.

## 2. What was audited, and how

Read-only inputs: `brief.md`, `cycle/public/` (metadata only), and
`cycle/upstream/{DeepInfer,gufo,ktransformers}` at the recorded revisions. Public research was
restricted to unauthenticated GETs of primary model cards, official code, tokenizer metadata
and config.

The audit is mechanical rather than argumentative: `mtpcheck.py` parses container metadata,
normalizes it into one contract record per artifact, then answers per-dimension
MATCH / MISMATCH / UNKNOWN. A metadata MATCH is a **necessary** condition only. The checker
cannot prove numerical equivalence and says so in its own output.

## 3. Contract matrix

`M` = match, `X` = mismatch, `?` = unknown (absent evidence is unknown, never match).

| Dimension | DeepSeek V4.1 Flash | Mistral 5 Flash (consolidated) | OBLITERATUS GGUF |
| --- | --- | --- | --- |
| Vocab size | 129,280 | 262,144 | 262,144 |
| Tokenizer kind | ? (no local tokenizer file) | ? (tekken.json not in inputs) | gpt2 BPE, pre `tekken-num3` |
| Token array | ? | ? | 262,144 tokens, sha256 `bd6084c8…` |
| Merges | ? | ? | 532,391, **ignored** by llama.cpp for this pre-type |
| bos / eos / pad / unk | 0 / 1 / 2 (config) | ? | 1 / 2 / 11 / 0 |
| add_bos / add_eos | false / false (tokenizer_config) | ? | true / false |
| Rope theta | 10,000 | 10,000 | 10,000 |
| Rope dim / head dim / heads | 64 / 512 / 64 | ? / 256 / 32 | ? / 256 / 32 |
| YaRN factor, beta fast/slow, orig len | 16, 32/1, 65,536 | ? | ? |
| Sliding window | 128 | ? | ? |
| Max positions | 1,048,576 | 1,048,576 | 1,048,576 |
| Recurrence (GDP) conv / groups / state / rank / decay_min / streams | none | 4 / 40 / 128 / 40 / −20 / 3 | 4 / 40 / 128 / 40 / −20 / 3 |
| MTP stages / depth / block | 3 / ? / 5 | 1 / 3 / ? | none |
| MTP namespace | `mtp.<stage>.*` | `mtp_layers.<i>.*` | none |
| Tensors (dtype histogram) | 96,085 (all UNKNOWN — index only) | 77,432 (BF16 1,619 / F32 37 / U8 75,776) | 1,348 (F32 770 / BF16 506 / MXFP4 72) |
| Provenance | native | native | finetune `OBLITERATED-ONPOLICY200`, abliterated tags |

## 4. Findings

### 4.1 DeepSeek V4.1 Flash — native DSpark head is real and internally consistent

The checkpoint really carries the head its config declares. 2,401 `mtp.*` tensors; all three
stages carry a complete block (MLA-style attention with `attn_sink`, MoE, hyper-connection
mixers); per stage exactly 384 expert weight tensors = 128 experts x w1/w2/w3, matching
`dspark_n_routed_experts=128` while the trunk uses 384 experts x 3. First stage only:
`main_proj.weight/.scale` and `main_norm.weight`. Last stage only: `norm.weight`,
`markov_head.embed.weight`, `markov_head.head.weight`, `confidence_head.proj.weight`.
The draft stages carry **no** indexer and **no** KV compressor — the official
`inference/model.py` asserts `compress_ratio == 0` in `DSparkAttention`, so draft attention is
sliding-window only. The trunk owns exactly one `embed.weight`, one `head.weight`, one
`norm.weight`: the drafter owns none of them.

Two metadata inconsistencies inside one revision, both real:

1. `config.json` declares `pad_token_id: 2` (and `engram_pad_token_id: 2`) while
   `tokenizer_config.json` sets the pad token *string* to `<｜end▁of▁sentence｜>`, which is
   `eos_token_id: 1`. Padding id and padding token disagree.
2. `config.json` calls the stage count `num_nextn_predict_layers`; the official
   `inference/config.json` calls it `n_mtp_layers`. Same for
   `num_experts_per_tok`/`n_activated_experts` and `hidden_size`/`dim`. A loader that reads
   only one spelling silently gets defaults.

Unverified: that `dspark_noise_token_id = 128799` is a real vocabulary entry. It is inside
`vocab_size` (129,280), which is all metadata can say; the check needs `tokenizer.json`
(6.4 MB, outside the download budget). `mtpcheck.py` implements the check and reports it as
range-only when the tokenizer is absent.

### 4.2 Mistral 5 Flash — the tensor index is not the pattern position

`params.json` declares `n_layers: 92` and a 92-character `hybrid_layer_pattern` (40 `M` GDP
sublayers, 12 `*` sparse-MQA sublayers, 36 `E` MoE sublayers, 4 `-` dense sublayers). The
checkpoint has only **56 distinct `layers.N` indices**, and **all 36 `E` positions carry no
tensors of their own** — the MoE for sublayer *i* is stored under index *i-1*, fused with the
preceding attention sublayer. `mtpcheck.py sublayers` reports
`identity_mapping_holds: false` with the 36 orphan positions listed.

This is why both official loaders carry an explicit mapping (`blocks_of_sublayers(...)` in
vLLM, `layer_index[]` in SGLang) and why vLLM raises when a sublayer index exceeds the pattern
length. A HaloMesh loader that assumes `layers.i == pattern[i]` would attach every MoE to the
wrong sublayer.

### 4.3 Mistral 5 Flash — an unresolved precision question

Both official loaders convert `BF16 + qscale_weight` pairs into MXFP8 + UE8M0 at load time and
raise `"MXFP8 target layers missing qscale_weight"` when the pairs are absent. The supplied 13
headers contain **no `qscale_weight` tensor at all** — the only scale tensors are the experts'
`weight_scale` (block 32, U8). The public repo's file list has no separate scale file either.

So either the MXFP8 trunk path does not apply to this revision (trunk stays BF16), or the
loaders expect tensors this revision does not ship. The model card says the model was
"trained ... at MXFP8 precision" and that "quantization is auto-detected from the checkpoint".
I cannot resolve this from metadata. It matters: if serving requires a load-time BF16 to MXFP8
conversion, that is a precision change relative to the published bytes, and the "never
re-quantize" rule needs an explicit answer before any Mistral 5 Flash target is considered.

### 4.4 OBLITERATUS NemoChonk Flash GGUF — four independent disqualifications

1. **No MTP head.** 0 of 1,348 tensors match any mtp/nextn/draft/markov/confidence pattern, and
   the public repo states the shards are built `--no-mtp`. Native drafting is simply absent.
2. **Modified weights.** `general.finetune = "OBLITERATED-ONPOLICY200"`, tags include
   `abliterated`/`uncensored`, base model is the stock NemoChonk Flash Preview. The public
   description is an abliterated, zero-LoRA release.
3. **The container is not the published checkpoint.** Concrete examples from the metadata:
   - `blk.0.attn_q.weight [5632, 5120]` BF16 vs `layers.0.attention.wq.weight [5120, 5632]`
     BF16 — transposed.
   - `blk.0.attn_norm.weight [5632]` **F32** vs `layers.0.attention_norm.weight [5632]`
     **BF16** — widened; same for `ssm_a` vs `decay.A_log` and `hc_attn_read` vs
     `read_logit`. 770 F32 tensors in the GGUF against 37 in the consolidated checkpoint.
   - 512 per-expert U8 weight+scale pairs per layer collapse into one MXFP4 tensor per layer
     (72 MXFP4 tensors total).
   - 92 sublayers collapse into 52 contiguous blocks; the MTP head is dropped.
   `general.file_type = 32` is `LLAMA_FTYPE_MOSTLY_BF16`; tensor type 39 is
   `GGML_TYPE_MXFP4`, type 30 is `GGML_TYPE_BF16` (llama.cpp master).
4. **Provenance of the exact local file is not pinned.** `general.name` reads
   "NemoChonk Flash 422B OBLITERATED V8 ONPOLICY200", which does not match the public repo name
   `NemoChonk-Flash-422B-A24B-OBLITERATED-GGUF`. Architecture, split count, tensor inventory
   and tokenizer all match that family, but I cannot tie the local bytes to a revision.

Point 3 alone would break exact parity with the native artifact even if the weights were
untouched: F32 norms and transposed layouts are different arithmetic, not different packaging.

### 4.5 Spellbreak — the head is original, the target is not

`spellbreak/NemoChonk-Flash-422B-A24B-uncensored` publishes `MANIFEST.json`, which is the
cleanest "original vs modified" evidence available anywhere in this audit:

- `edited_tensors: 208`, `unchanged_tensors: 77224` — the sum is 77,432, exactly the tensor
  count in the 13 headers.
- `schema_diff.identical: true`, `dtype_changes_count: 0`, `dropped_keys_count: 0`,
  `config_changed: false`, `index_changed: false`, `weight_bytes_delta: 0`.
- `mean_rel_delta: 0.012386`, `max_rel_delta: 0.036943`.
- The 208 edited names are exactly `layers.N.attention.w{q,k,v,o}.weight` x 52 each — every
  trunk attention projection, nothing else. **Zero MTP tensors were edited.**

So the Spellbreak MTP head is byte-identical to upstream Mistral's. That does not rescue it:
the head consumes `target_activation_layers = "-1"` hidden states and the shared lm_head, so on
a Spellbreak trunk it is fed activations from a trunk it was never trained with. The
correctness argument is unaffected (rejection sampling preserves whatever the target
distribution is), but the acceptance rate would be measuring a mismatched pair, and the target
itself violates the native-weights rule.

The manifest also carries per-tensor `sha256_orig` and `sha256_merged`. That is a
weights-free provenance check waiting to be used — but the manifest does not document the
hashing convention, so I cannot claim a loader could reproduce it. Marked unknown.

### 4.6 Tokenizer and detokenization

The GGUF's tokenizer was checked against the upstream `tekken.json` (Range GET of the first
400,001 bytes at revision `5941d164…`):

- Every one of the 3,488 parseable `{rank, token_bytes}` entries appears in the GGUF token
  array at **index = rank + 1000**, with zero missing. `mtpcheck.py tokshift` reports a single
  constant offset of 1000.
- `tekken.json` declares `num_vocab_tokens: 262144` and `default_num_special_tokens: 1000`;
  the GGUF has 262,144 tokens with exactly 1,000 leading special tokens.
- `params.json` declares `image_token_id: 10`, `image_break_token_id: 12`,
  `image_end_token_id: 13`, and the GGUF array holds `[IMG]`, `[IMG_BREAK]`, `[IMG_END]` at
  exactly those ids (`mtpcheck.py specials`). So the specials-first id space is the model's
  own convention, not a converter artifact: **token id = tekken rank + 1000**.
- `tokenizer.ggml.pre = "tekken-num3"` maps in llama.cpp to
  `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3` with `clean_spaces = false`, `ignore_merges = true`,
  `add_bos = true`. The 532,391 merges in the file are therefore **decorative** for this
  pre-type. The upstream pattern's numeric rule `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))` is
  what "num3" names, so the correspondence is real.
- The model card calls the tokenizer "n4-v6"; the tokenizer file says `version: "v15"`; neither
  string appears in llama.cpp. Documentation-level naming, not a functional mismatch.

Unknown: whether a HF-BPE path (which *does* consume merges) agrees with llama.cpp's
merge-ignoring Tekken path on any given string. That needs a tokenization differential test,
not metadata.

### 4.7 Sampling and RNG contracts (DeepInfer, the only engine here with a full loop)

The official DeepSeek inference repo provides `forward_spec` but nothing calls it — the source
says the speculative-decoding loop "is out of scope for this repo". The acceptance contract is
therefore engine-defined. DeepInfer's, which is the concrete one available:

- Rejection sampling that "retain[s] draft tokens ... while preserving the target
  distribution". Draft tokens must be drawn from the **full** draft distribution.
- Probabilities are fixed point: `w[i] = min(floor(p * 2**31), 2**31 - 1)`; each row's integer
  mass must be in `(0, 3_000_000_000]`; the candidate's integer draft weight must be positive.
- Acceptance uses stream `3 * sample_position + 2`, independent of the draft stream; draft
  sampling uses `tag="mtp"` (seed offset 1,000,000,007) and
  `sample_position + (step+1) * 10_000_019`.
- Hard bound: `runtime_max_model_len <= 10_000_019` or the DFlash constructor raises. At
  1,048,576 the stock model is inside it.
- Outside mass is a virtual token with zero target weight, so a top-k-truncated draft proposal
  is still exact **provided** the recorded probabilities are un-renormalized and the outside
  mass is exact. Any renormalization silently biases the accepted distribution.
- The draft must use the real EOS id while targets defer EOS with -1.
- The knob is named `DEEPINFER_USE_NEXTN_DECODE` but sets the draft **block size**; valid
  values are `[0, dspark_block_size]`, and the stage count is asserted separately against
  `num_nextn_predict_layers`. Enabling it also resizes state: the SWA ring reserve becomes
  `max(business_limit, 3 * block + 1)` = 16 extra rows per ring at block 5.
- Upstream ships a KL test comparing speculative decode logprobs against a full prefill with
  `max_kl = 0.0` for `use_nextn_decode=5`. It compares logprobs, not tokens.

### 4.8 Naming collisions that will bite a portability lane

"Dflash" names at least three unrelated things: DeepSeek's DSpark/DFlash head (markov +
confidence + sliding-window rings, `mtp.*` namespace); llama.cpp's separate `dflash`
architecture (Qwen/Inkling selector drafter with `dflash.target_layers`, `selector_top_k`,
non-causal block attention, `mask_token_id`); and gufo's "lucebox" drafter container with
`general.architecture = "deepseek41-dflash-draft"` and renamed tensors
(`dflash.fc.weight`, `dflash.hidden_norm.weight`, `dflash.dspark.markov.w1/w2`).
[Local workflow details omitted.]
compatibility checker keyed on names would pass all of these.

## 5. Proposal-only requirements vs reuse of target state

This is the distinction the assignment asks for, and it is not cosmetic.

**Safe to adopt as an algorithm anywhere (no target coupling):** the rejection-sampling
acceptance rule and its fixed-point mass constraints; a separate acceptance RNG stream; a
draft-stream seed offset; a per-step position hash; an exactness-preserving treatment of
truncated draft proposals; a confidence head that only predicts acceptance and never gates
correctness.

**Only meaningful inside the target's own forward pass (target-state reuse):** both native
heads fail this test.

| Requirement | DeepSeek DSpark | Mistral 5 MTP |
| --- | --- | --- |
| Own embedding | no — reuses the trunk `embed.weight` | no — `set_embed_and_head` shares the target's weight |
| Own lm_head | no — reuses the trunk `head.weight` | no — `set_lm_head_from_target`; SGLang raises "needs the target's lm_head (EAGLE v2)" |
| Target hidden states | yes — features from layers 37, 38, 39 through `main_proj` | yes — `forward_batch.spec_info.hidden_states`, `target_activation_layers = "-1"` |
| Draft KV written from target features | yes — `update_main_cache` projects target features into every stage's ring | not observed in the supplied sources |
| Shares the target's SWA cache layout | yes — asserts the draft window equals the main window | n/a |

`mtpcheck.py native` reports this as `state_coupling`: for both models
`draft_owns_embedding: false`, `draft_owns_lm_head: false`, `needs_target_hidden_states: true`.
The practical consequence for HaloMesh is that neither head is a separable "cheaper model" that
could live in another process, another rank, or another memory budget. It is extra work inside
the target's critical path, and it competes for the same unified memory.

## 6. The checker, its controls, and its negative control

`mtpcheck.py` (single file, stdlib only) reads GGUF headers, safetensors headers and indexes,
and config JSON; it never reads tensor data and never touches the network. The GGUF reader
streams only the header region and hashes exactly the bytes it consumes, so a real 45 GB
shard costs a few megabytes rather than a full read.

- `scan` builds a normalized contract; `native` verifies a checkpoint carries its declared
  head; `compare` gives per-dimension verdicts; `tokshift`, `specials` and `sublayers` are
  the three targeted contract checks.
- 50 fixture files: one base pair, 40 single-dimension corruptions (two of which assert
  UNKNOWN instead of MISMATCH) and 7 native-MTP fixtures, plus `expectations.json`. `selftest`
  requires each corruption to break exactly its own dimension and nothing else, and requires
  the absent-evidence fixtures to read UNKNOWN rather than MATCH or MISMATCH.
- **Negative control:** a one-line mutant that makes the comparator always answer MATCH fails
  34 of the 40 corruptions (`results/negative_control.txt`). The 6 that still pass are exactly
  the ones implemented outside the comparator — 2 provenance-gate fixtures, 2
  absent-evidence fixtures, and the 2 array-hash rows. The suite is discriminating, not
  decorative.
- Two real bugs were found by running it, not by reading it: the per-stage weight count rule
  (w1/w2/w3 collapse to one pattern, so the count is a multiple of the stage count, not equal
  to it) and the HF config normalizer never being wired in (nested `text_config` fields were
  silently coming from the inference config instead). Both are fixed; the first run's false
  MISMATCHes are why `native_deepseek` exited 1.

Verdict counts from the final run:

| Comparison | MATCH | MISMATCH | UNKNOWN | Compatible? |
| --- | --- | --- | --- | --- |
| DeepSeek vs itself | 21 | 0 | 19 | yes |
| Mistral vs itself | 17 | 0 | 23 | yes |
| Mistral (consolidated) vs OBLITERATUS GGUF | 11 | 3 | 26 | no |
| DeepSeek vs Mistral | 3 | 7 | 30 | no |

The Mistral-vs-GGUF mismatches are `tensor_names`, `dtype_histogram` and
`native_weights_gate`. The 11 matches are the ones that should match — vocab size, rope theta,
head dim, head count, max positions, and the whole GDP recurrence block — which is exactly why
a "the numbers look the same" check would have passed this file.

## 7. Negative findings, preserved

- The OBLITERATUS GGUF passes every numeric architecture check and still fails the audit.
- Spellbreak's MTP head is unmodified and still unusable, because the head's inputs changed.
- DeepSeek's own reference implementation does not implement the speculative loop, so there is
  no official acceptance semantics to inherit.
- A third-party ktransformers tutorial claims the V4-Flash NextN head runs "EAGLE-style" for
  about 1.2x single-request decode with a 90% accept rate at chain depth 1, on 8x RTX 5090.
  That is an unverified vendor claim on different hardware. It is not evidence for HaloMesh and
  it is not a measurement.
[Local workflow details omitted.]

## 8. Unknowns, and the check that would close each

| Unknown | Closing check |
| --- | --- |
| DeepSeek tensor shapes and dtypes | read the 48 safetensors headers (index gives names only) |
| `dspark_noise_token_id` exists in the vocab | `tokenizer.json` (6.4 MB) lookup of id 128799 |
| Mistral trunk precision (BF16 vs MXFP8 via qscale) | compare the published file list against a loader run; or ask Mistral |
| Base Mistral tokenizer contract | full `tekken.json` (33.5 MB) fingerprint against the GGUF array |
| Merges semantics for a HF-BPE path | tokenization differential test on fixed strings |
| Local GGUF revision | compare shard sizes/hashes against the public repo |
| Spellbreak manifest hash convention | read the publisher's merge script |
| Acceptance rate and any speed effect | isolated hardware protocol below |

## 9. Future isolated hardware protocol (not authorized now)

Single isolated node, stock weights only, no second model. With the target and its own native
head, at identical sampling settings, measure: accepted tokens per verified block; slowest
stream floor with eight sessions; TTFT delta with the head enabled versus disabled; and the
native memory cost of the enlarged SWA ring reserve. Pass only if greedy **and** temp>0 outputs
are token-identical with the head on and off. Report all four contract dimensions together.
Any second-model drafter needs its own memory budget line and its own parity run.

## 10. Retention and fallback

Retain: `mtpcheck.py`, the fixtures, and the three contract records. If no candidate passes on
real hardware, the honest result is "no native drafting available under the exactness contract"
and the decode lane must find its 3x elsewhere. Nothing here should be read as a speed
opportunity.

## 11. Commands, checksums, artifacts

Reproduce everything (one job, core 13):

    bash work/e02/run.sh

Artifacts (relative to `work/e02/`):

- `mtpcheck.py` — the checker; `make_fixtures.py` regenerates `fixtures/` byte-identically
- `fixtures/` — 50 fixtures + `expectations.json`
- `public/` — three small public DeepSeek metadata files and a 400,001-byte head of
  `tekken.json`, each fetched from a pinned revision URL
- `results/` — `contract_*.json`, `native_*.json`, `cmp_*.json`, `tokshift.json`,
  `specials.json`, `sublayers.json`, `selftest.txt`, `negative_control.txt`,
  `SHA256SUMS`, `INPUT_SHA256SUMS`, `run.log`

Result checksums (`results/SHA256SUMS`):

    cea2d277a484c5f30cc1c19fc749fa4ffac6159ac0e10059c694c6930df6f7c4  contract_deepseek.json
    7b4c65125ee4259e6f3089bffdd1e2121422208ce1a9140c261102d1b23f066b  contract_mistral.json
    1640f0e42007ac20d09d7b529d6b3d4adafe1f055e49f3fa457ac14dc3ea2115  contract_gguf.json
    8b3dfa5f373db001a3044f500bc36e3e3beb7d93bf09576c71e9de9df9d63f9e  native_deepseek.json
    344502771f7af5c5035b75cb2f5e0b37861d2620cd2b39085e81ceae11080aa5  native_mistral.json
    d6fa4c4150fe7ee7225af091de90bbf48a0d19bdc01d4a3112e061a95e5efd43  native_gguf.json
    3447cf7f77c2f520b17eb4583f23e7b4eb8b9d352b4ac0943c354a16ca92a5e9  cmp_mistral_vs_gguf.json
    d9b31e40d71824a51c69ce14d3bf56c0f4bc55134af870afea8ef38b287675f9  cmp_deepseek_vs_mistral.json
    8ea76be078ec32a29adac12d768a1062b60999072f66a59732202dd85689b22c  tokshift.json
    1d1ef18e2ac129fe2a4106166510f205c3716b9e44e9769773274ca9dc3ae497  specials.json
    5cf8d1b62832cc2768b97fd544160bba7a7aee6f2c70d5f79d483653815d1f41  sublayers.json

Input checksums (`results/INPUT_SHA256SUMS`, cycle inputs, read-only):

    8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879  ds-stock-config.json
    defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e  ds-stock-model.safetensors.index.json
    3221b7d58b504dac6e2761ea38259f5373edddf5edf35be4f7c6245cc1b7fc65  params.json
    54cc5c5388dfa8d5158bfc20f8a57fdb749169324e895fe85351d5fa1107130f  consolidated.safetensors.index.json

`ds-stock-config.json` is byte-identical to the public
`deepseek-ai/DeepSeek-V4.1-Flash-1214` `config.json` at revision `1589eba…`, and the local
index file size (7,470,294) matches the public API's reported size; `params.json` (3,619) and
`consolidated.safetensors.index.json` (6,574,724) match the public Mistral repo's sizes at
revision `5941d16…`.

## 12. Public research log

- `https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1214` — sha
  `1589ebaad349c28fa53ee02584ff0b48c1728522`, last modified 2026-12-14; file list.
  `resolve/1589eba…/config.json`, `inference/config.json`, `tokenizer_config.json` saved
  under `public/`; `inference/model.py` (61,669 bytes) read for `DSparkAttention`,
  `DSparkBlock`, `DSparkConfidenceHead`, `get_moe_config`, the draft window mask, and the
  "speculative-decoding loop itself is out of scope" comment.
- `https://huggingface.co/api/models/mistralai/NemoChonk-Flash-422B-A24B-Preview` — sha
  `5941d164b2d55751022d52304750b9878eafac29`, last modified 2026-12-18; 13 consolidated
  shards + `params.json` + `tekken.json`; card text on 92 sublayers, 512 experts top-10,
  "multi-token prediction trained from scratch", MXFP8 training precision, "n4-v6 (~262k
  vocabulary)", "Both checkpoints include 3-token MTP speculative decoding", and the vLLM
  `{"method":"mtp","num_speculative_tokens":3}` invocation.
  `resolve/5941d16…/tekken.json` read as a Range GET of bytes 0-400,000.
- `https://huggingface.co/api/models/spellbreak/NemoChonk-Flash-422B-A24B-uncensored` — sha
  `dde188975b8b9f5dc26fdf4d3ae5eb84509b4ba2`, last modified 2026-12-27,
  `base_model_relation: finetune`; `MANIFEST.json` (72,252 bytes) read in full for the edit
  counts, schema diff, deltas and the edited-tensor name list.
- `https://huggingface.co/api/models/OBLITERATUS/NemoChonk-Flash-422B-A24B-OBLITERATED-GGUF` —
  sha `c6d17ad5429a9aa29b7e0e7808e4c2673e24c2e6`, last modified 2026-12-18; 6 shards plus
  `mmproj`, `gguf.architecture: nemochonk`; card text "Native MXFP4 routed experts (lossless)
  + BF16 trunk (`--no-mtp`)" and the llama.cpp requirement.
- llama.cpp master: `ggml/include/ggml.h` (`GGML_TYPE_BF16 = 30`, `GGML_TYPE_MXFP4 = 39`),
  `include/llama.h` (`LLAMA_FTYPE_MOSTLY_BF16 = 32`), `src/llama-vocab.cpp`
  (`tekken-num3` branch: `clean_spaces=false`, `ignore_merges=true`, `add_bos=true`),
  `src/llama-arch.cpp` (`nemochonk` and a separate `dflash` architecture;
  `LLM_TENSOR_NEXTN_*`).
- Local upstream snapshots read (never executed): DeepInfer
  `cdd32f0ce5827ccdb817745d961d27c5353ec61e`, gufo
  `cc8a9bf5b535a0092a792d7c1238849bcbdcc888`, ktransformers
  `ae67a6b0d5b55a13d557dcd6ee5a8af20e8b7876`.
- Local cycle metadata read: `ds-stock-config.json`, `ds-stock-model.safetensors.index.json`,
  `params.json`, `consolidated.safetensors.index.json`, the 13 `flash/*-header.bin`,
  `gguf/0..6`, `reference-readme.txt`, `sglang-mistral_large_5.txt`,
  `sglang-nemotron_shortcut.txt`, `official-model.txt`, `official-moe.txt`,
  `official-mlp.txt`, `official-mxfp4_routed_experts.txt`, `official-wide_residual.txt`,
  `vllm-activation.txt`, `vllm-moe.txt`, `vllm-ocp_mx_routed_dequant.txt`,
  `ds-stock-README.md`.

## 13. Dependencies and dissent

- **F01 (correctness)** owns the parity test that any acceptance rule must pass; §4.7 gives the
  constraints that rule has to satisfy, including the un-renormalized-proposal requirement.
- **E01 (portability)** should carry §4.2 (sublayer-to-index mapping) and §4.6 (id = rank + 1000)
  into any loader work; both are silent-corruption traps, not crashes.
- **A01 (decode)** should treat §5 as a hard constraint: a native head is not a separable
  drafter, and its state cost lands in the same budget.
- Dissent worth recording: I would not treat the Mistral native head as cleared until §4.3 is
  answered. A load-time BF16-to-MXFP8 conversion, if it is in fact required, is a precision
  change relative to the published bytes and belongs in the quarantined bucket until Mistral
  confirms the published precision.
