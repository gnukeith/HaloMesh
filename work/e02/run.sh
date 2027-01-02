#!/usr/bin/env bash
# E02 reproducible audit run. Development CPU only, one job, pinned to the assigned core.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PUB="${HM_CYCLE_PUBLIC:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/public}"
OUT="$HERE/results"
mkdir -p "$OUT"
PY="taskset -c 13 python3"

echo "== selftest (adversarial fixtures)"
$PY "$HERE/mtpcheck.py" selftest --fixtures "$HERE/fixtures" | tee "$OUT/selftest.txt"

echo "== scan DeepSeek V4.1 Flash (HF config + safetensors index, metadata only)"
$PY "$HERE/mtpcheck.py" scan --hf-config "$PUB/ds-stock-config.json" \
    --inference-config "$HERE/public/ds-inference-config.json" \
    --st-index "$PUB/ds-stock-model.safetensors.index.json" \
    --label deepseek-v4.1-flash-1214 -o "$OUT/contract_deepseek.json"

echo "== scan Mistral 5 Flash consolidated (params.json + 13 safetensors headers)"
$PY "$HERE/mtpcheck.py" scan --params "$PUB/params.json" \
    $(for f in "$PUB"/flash/consolidated-*-header.bin; do printf -- "--st-header %s " "$f"; done) \
    --architecture nemochonk --label mistral5-flash-consolidated -o "$OUT/contract_mistral.json"

echo "== scan OBLITERATUS NemoChonk Flash GGUF (6 text shards, metadata prefix only)"
$PY "$HERE/mtpcheck.py" scan \
    $(for i in 0 1 2 3 4 5; do printf -- "--gguf %s " "$PUB/gguf/$i"; done) \
    --id-shift 1000 --label obliteratus-nemochonk-flash-gguf -o "$OUT/contract_gguf.json"

echo "== tokenizer id-shift verification against upstream tekken.json head"
$PY "$HERE/mtpcheck.py" tokshift --gguf "$PUB/gguf/0" \
    --tekken-head "$HERE/public/mistral-tekken-head-400k.bin" | tee "$OUT/tokshift.json"

echo "== declared special-token ids vs the container token array"
$PY "$HERE/mtpcheck.py" specials --gguf "$PUB/gguf/0" --params "$PUB/params.json" | tee "$OUT/specials.json"

echo "== hybrid-pattern / tensor-index alignment (Mistral consolidated)"
$PY "$HERE/mtpcheck.py" sublayers --params "$PUB/params.json" \
    $(for f in "$PUB"/flash/consolidated-*-header.bin; do printf -- "--st-header %s " "$f"; done) > "$OUT/sublayers.json"; echo "exit=$?"

echo "== native MTP verification"
for m in deepseek mistral gguf; do
  echo "--- $m"
  $PY "$HERE/mtpcheck.py" native "$OUT/contract_$m.json" > "$OUT/native_$m.json"; echo "exit=$?"
done

echo "== comparisons"
$PY "$HERE/mtpcheck.py" compare "$OUT/contract_deepseek.json" "$OUT/contract_deepseek.json" > "$OUT/cmp_deepseek_self.json"; echo "deepseek self exit=$?"
$PY "$HERE/mtpcheck.py" compare "$OUT/contract_mistral.json" "$OUT/contract_mistral.json" > "$OUT/cmp_mistral_self.json"; echo "mistral self exit=$?"
$PY "$HERE/mtpcheck.py" compare "$OUT/contract_mistral.json" "$OUT/contract_gguf.json" > "$OUT/cmp_mistral_vs_gguf.json"; echo "mistral vs gguf exit=$?"
$PY "$HERE/mtpcheck.py" compare "$OUT/contract_deepseek.json" "$OUT/contract_mistral.json" > "$OUT/cmp_deepseek_vs_mistral.json"; echo "deepseek vs mistral exit=$?"

echo "== checksums"
( cd "$OUT" && sha256sum ./*.json ) | tee "$OUT/SHA256SUMS"
( cd "$PUB" && sha256sum ds-stock-config.json ds-stock-model.safetensors.index.json params.json consolidated.safetensors.index.json ) | tee "$OUT/INPUT_SHA256SUMS"
echo "done"
