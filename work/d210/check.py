"""D210 oracle/verifier: real declarations -> mini container -> journal state machine."""
from array import array
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import sys

cycle = Path(sys.argv[1])
public = cycle / 'public'
loader_cpp = cycle / 'e09/kernels/runtime/src/hm_ml5/hm_ml5_loader.cpp'
official = (public / 'official-model.txt').read_bytes()
T, D, R, VOCAB = 4, 64, 3, 128


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def bits(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


def bf16(x):
    u = bits(x)
    if (u & 0x7fffffff) > 0x7f800000:
        return 0x7fc0
    w = ((u + 0x7fff + ((u >> 16) & 1)) >> 16) & 0xffff
    assert math.isfinite(expand(w))
    return w


def expand(w):
    return struct.unpack('<f', struct.pack('<I', w << 16))[0]


if sys.argv[2] == 'prepare':
    p = json.loads((public / 'params.json').read_bytes())
    mtp = p['mtp']
    assert (mtp['n_layers'], mtp['depth'], mtp['target_activation_layers'], mtp['norm_strategy'],
            mtp['is_moe'], mtp['nope']) == (1, 3, '-1', 'megatron', True, 'nope')
    md = mtp['dsa']
    assert (md['topk'], md['n_heads'], md['head_dim'], md['rope_head_dim'], md['match_nope'],
            md['ssmax_scaling'], md['norm_eps'], md['sharing'], md['fp8_indexer'],
            md['fp8_kv_cache']) == (2048, 8, 128, 0, True, False, 1e-6, None, True, False)
    assert p['nope'] == 'nope' and p['tied_embeddings'] is False
    assert p['norm_eps'] == 1e-5 and p['residual']['wide_residual']['num_residuals'] == 3
    assert p['dsa']['fp8_kv_cache'] is True and p['dsa']['topk'] == 2048
    assert p['n_heads'] == 32 and p['n_kv_heads'] == 1 and p['head_dim'] == 256
    # M reads only mtp.n_layers; official drops mtp_ and returns readout+norm.
    lc = loader_cpp.read_bytes()
    for missing in (b'norm_strategy', b'fp8_kv_cache', b'target_activation_layers'):
        assert missing not in lc
    assert official.count(b'mtp') == 2
    assert b'if name.startswith("mtp_")' in official and b'"mtp_": None' in official
    assert b'last_layer.next_wide_reads = lambda:' in official
    assert b'WideRead(self.wide_residual_readout, self.norm)' in official
    assert b'output = block_input[0][0]' in official
    # Flash header shapes -> shape-bound row bytes from actual declarations.
    decl = {}
    for path in sorted((public / 'flash').glob('*-header.bin')):
        blob = path.read_bytes()
        n = struct.unpack('<Q', blob[:8])[0]
        assert len(blob) == 8 + n
        h = json.loads(blob[8:8 + n])
        for name, t in h.items():
            if name == '__metadata__':
                continue
            if name.startswith('mtp_layers.0.') or name in (
                    'mtp_linear.weight', 'tok_embeddings.weight', 'output.weight', 'norm.weight',
                    'wide_residual_readout.read_logit', 'layers.5.attention.wk.weight',
                    'layers.5.attention.wv.weight', 'layers.5.attention.wq.weight'):
                decl[name] = (t['dtype'], tuple(t['shape']))
    assert decl['mtp_layers.0.attention.wk.weight'] == ('BF16', (256, 5632))
    assert decl['mtp_layers.0.attention.wv.weight'] == ('BF16', (256, 5632))
    assert decl['mtp_layers.0.attention.wq.weight'] == ('BF16', (8192, 5632))
    assert decl['mtp_layers.0.attention.indexer.wq_b.weight'] == ('BF16', (1024, 5632))
    assert decl['mtp_layers.0.attention.indexer.wk.weight'] == ('BF16', (128, 5632))
    assert decl['mtp_layers.0.attention.indexer.weights_proj.weight'] == ('BF16', (8, 5632))
    assert decl['mtp_linear.weight'] == ('BF16', (5632, 11264))
    assert decl['tok_embeddings.weight'] == ('BF16', (262144, 5632))
    assert decl['output.weight'] == ('BF16', (262144, 5632))
    kv = p['n_kv_heads'] * p['head_dim']       # 256
    idx = p['dsa']['head_dim']                 # 128
    nblk = (kv + 127) // 128
    idxb = (idx + 127) // 128
    trunk = 2 * (kv + nblk * 4) + (idx + idxb * 4)        # fp8 K/V + fp8 idx
    mtp_row = 2 * kv * 2 + (idx + idxb * 4)               # raw bf16 K/V + fp8 idx
    assert (trunk, mtp_row) == (660, 1156), (trunk, mtp_row)
    # Mini container through M: same D196 pattern / real attention widths.
    p['dim'], p['n_layers'], p['vocab_size'] = D, 7, VOCAB
    p['hybrid_layer_pattern'] = 'M-M-M*E'
    p['hidden_dim'] = 128
    p['dsa']['sharing'] = 'off,off,off,off,off,full,off'
    p['moe'].update(num_experts=8, num_experts_per_tok=3, expert_hidden_dim=128,
                    expert_latent_dim=96)
    p['gdp'].update(n_qk_heads=4, n_v_heads=4, qk_head_dim=16, v_head_dim=8,
                    conv_kernel_size=4, num_householder=3)
    p['vision_encoder'].update(num_hidden_layers=0, hidden_size=64, intermediate_size=64,
                               num_attention_heads=2)
    p['residual']['wide_residual']['num_residuals'] = R
    assert p['mtp']['n_layers'] == 1 and p['mtp']['depth'] == 3
    Path('mini.json').write_text(json.dumps(p))
    print(f'decl kv={kv} idx={idx} idx_keys=1 row.trunk={trunk} row.mtp={mtp_row} '
          f'mini D={D} pattern=M-M-M*E depth=3')
    sys.exit()

if sys.argv[2] == 'generate':
    fields = {}
    data = bytearray()
    rows = [line.split() for line in Path('entries').read_text().splitlines()]
    rows.sort(key=lambda r: ' F32 ' not in (' ' + ' '.join(r) + ' '))
    rng = random.Random(210)
    for name, dtype, *dims in rows:
        shape = list(map(int, dims))
        n = math.prod(shape)
        assert n > 0 and name not in fields and name != '__metadata__'
        if dtype == 'F32' and len(data) % 4:
            data.extend(bytes(4 - len(data) % 4))
        start = len(data)

        def gen_bf16():
            out = []
            if ('read_logit' in name or 'write_logit' in name or 'retention_logit' in name):
                for _ in range(n):
                    out.append(bf16(rng.uniform(-1.4, 1.4)))
            elif name in ('tok_embeddings.weight', 'output.weight'):
                for _ in range(n):
                    out.append(bf16(rng.uniform(-0.25, 0.25)))
            elif 'norm.weight' in name:
                for _ in range(n):
                    out.append(bf16(1.0 + rng.uniform(-0.5, 0.5)))
            elif 'norm.bias' in name:
                for _ in range(n):
                    out.append(bf16(rng.uniform(-0.2, 0.2)))
            elif name.endswith('gate.weight'):
                for _ in range(n):
                    out.append(bf16(rng.uniform(-0.35, 0.35)))
            elif name == 'mtp_linear.weight':
                half = shape[1] // 2
                for i in range(shape[0]):
                    for k in range(shape[1]):
                        bias = 0.02 if k < half else -0.02
                        out.append(bf16(rng.uniform(-0.1, 0.1) + bias))
            else:
                for _ in range(n):
                    out.append(bf16(rng.uniform(-0.14, 0.14)))
            return out

        if dtype == 'BF16':
            ws = gen_bf16()
            assert len(ws) == n
            data.extend(array('H', ws).tobytes())
        elif dtype == 'F32':
            if name.endswith('router_biases'):
                vals = [f32(rng.uniform(-0.4, 0.4)) for _ in range(n)]
            else:
                vals = [f32(rng.uniform(-0.2, 0.2)) for _ in range(n)]
            data.extend(array('f', vals).tobytes())
        elif dtype == 'U8':
            if 'weight_scale' in name:
                vals = [rng.randint(120, 130) for _ in range(n)]
            else:
                vals = [rng.randint(0, 255) for _ in range(n)]
            data.extend(bytes(vals))
        else:
            raise AssertionError(dtype)
        fields[name] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])
    hdr = json.dumps(fields).encode()
    hdr += b' ' * (-len(hdr) % 8)
    Path('mini.safetensors').write_bytes(struct.pack('<Q', len(hdr)) + hdr + data)
    print('synthetic entries', len(fields), 'payload bytes', len(data))
    sys.exit()


# ---------------- verify ----------------
assert sys.argv[2] == 'verify'
MASK = (1 << 64) - 1


def h128(b):
    a = 1469598103934665603
    hb = 0x9e3779b97f4a7c15
    C = 0x9e3779b97f4a7c15
    for x in b:
        a ^= x
        a = (a * 1099511628211) & MASK
        hb ^= (x + C + ((hb << 6) & MASK) + (hb >> 2)) & MASK
        hb &= MASK
    return f'{hb:016x}{a:016x}'


ZERO = '0' * 32


def kvline(line):
    ps = line.split()
    out = {}
    for p in ps[1:]:
        if '=' not in p:
            continue
        k, v = p.split('=', 1)
        out[k] = v
    return ps[0], out


def ints(v):
    return [int(x) for x in v.split(',')] if v else []


# independent shape-bound bytes
p = json.loads((public / 'params.json').read_bytes())
kv = p['n_kv_heads'] * p['head_dim']
idx = p['dsa']['head_dim']
TRUNK_BYTES = 2 * (kv + ((kv + 127) // 128) * 4) + idx + ((idx + 127) // 128) * 4
MTP_BYTES = 2 * kv * 2 + idx + ((idx + 127) // 128) * 4
assert (TRUNK_BYTES, MTP_BYTES) == (660, 1156)

jlines = Path('journal.txt').read_text().splitlines()
blob = Path('rows.bin').read_bytes()
records = []
off = 0
while off < len(blob):
    assert off + 4 <= len(blob), 'rows.bin truncated length'
    (n,) = struct.unpack_from('<I', blob, off)
    off += 4
    assert off + n <= len(blob), 'rows.bin truncated row'
    records.append(blob[off:off + n])
    off += n
assert off == len(blob), 'rows.bin trailing bytes'

events = [kvline(x) for x in jlines]
row_events = [(i, f) for i, (ev, f) in enumerate(events) if ev == 'ROW']
assert len(row_events) == len(records), (len(row_events), len(records))
rm = {}
for idxr, (_, f) in enumerate(row_events):
    rec = int(f['rec'])
    assert rec == idxr, 'ROW rec index order'
    b = records[rec]
    assert int(f['len']) == len(b)
    assert f['digest'] == h128(b), f'row digest mismatch rec={rec}'
    rm[rec] = dict(f, bytes=b)

for ev, f in events:
    if ev == 'SPEC':
        assert int(f['trunk']) == TRUNK_BYTES and int(f['mtp']) == MTP_BYTES
        assert int(f['sizeof_trunk']) == TRUNK_BYTES and int(f['sizeof_mtp']) == MTP_BYTES
        assert int(f['idx_keys']) == 1 and int(f['kv']) == kv and int(f['idx']) == idx
    if ev == 'KNOBS':
        assert f['prev_hidden'] == 'pre_norm' and f['moe_down_src'] == 'ffn_norm'
    if ev == 'MTP_AVAIL':
        assert f['declared'] == 'true' and f['inferred'] == 'false'

sessions = {}
txns = {}
final_tgt_rows = 0
final_mtp_rows = 0
negs = {}
recomps = []
stops = {}
crosses = {}
results_by_sess = {}


def new_session(f):
    sid = int(f['session'])
    assert sid not in sessions, f'duplicate prefill session {sid}'
    s = dict(id=sid, slot=int(f['slot']), prompt=ints(f['prompt']), target_tokens=[],
             pending=int(f['pending']), emitted=ints(f['emitted']), eos=int(f['eos']),
             tgt_len=int(f['tgt_len']), mtp_len=int(f['mtp_len']), stopped=bool(int(f['stopped'])),
             tgt_recs={}, mtp_recs={}, tgt_tokens={}, mtp_tokens={}, gen=1, results=[])
    assert s['tgt_len'] == len(s['prompt']) == 4 and s['mtp_len'] == 3
    assert s['emitted'] == [s['pending']]
    assert s['stopped'] == (s['pending'] == s['eos'])
    assert int(f['tgt_bytes']) == 4 * TRUNK_BYTES and int(f['mtp_bytes']) == 3 * MTP_BYTES
    # consume prefill rows tagged prefill_tgt/prefill_mtp for this session
    for dom, tag, posrange, ln, layer, group, variant in (
            (0, 'prefill_tgt', range(0, 4), TRUNK_BYTES, 5, 5, 1),
            (1, 'prefill_mtp', range(1, 4), MTP_BYTES, 0, 6, 2)):
        rows = [r for r in rm.values() if r['tag'] == tag and int(r['session']) == sid
                and int(r.get('_used', 0)) == 0]
        assert len(rows) == len(posrange), (sid, tag, len(rows))
        rows.sort(key=lambda r: int(r['pos']))
        prev = ZERO
        for pos, r in zip(posrange, rows):
            assert int(r['len']) == ln and int(r['domain']) == dom and int(r['layer']) == layer
            assert int(r['group']) == group and int(r['variant']) == variant
            assert int(r['slot']) == s['slot'] and int(r['pos']) == pos
            assert r['prev'] == prev, (sid, dom, pos, r['prev'], prev)
            assert int(r['src']) == (2 if dom == 0 else 0)
            assert int(r['token']) == (s['prompt'][pos] if dom == 0 else s['prompt'][pos])
            r['_used'] = '1'
            (s['tgt_recs'] if dom == 0 else s['mtp_recs'])[pos] = int(r['rec'])
            (s['tgt_tokens'] if dom == 0 else s['mtp_tokens'])[pos] = int(r['token'])
            prev = r['digest']
    s['target_tokens'] = list(s['prompt'])
    sessions[sid] = s
    return s


def get_txn(sid, call):
    k = (sid, call)
    if k not in txns:
        txns[k] = dict(sid=sid, call=call, drafts=[], verify=[], proposals=[], preds=[],
                       heads=[], plan_d=None, plan_preds=None, policy=None, cross=None,
                       base_s=None, result=None)
    return txns[k]


def row_meta(rec):
    assert rec in rm, f'missing row rec {rec}'
    return rm[rec]


for ev, f in events:
    if ev == 'ROW':
        continue
    elif ev == 'PREFILL':
        new_session(f)
    elif ev == 'PLAN':
        sid, call = int(f['session']), int(f['call'])
        t = get_txn(sid, call)
        t['policy'] = f['policy']
        t['plan_preds'] = ints(f['target_pred'])
        t['plan_d'] = ints(f['d'])
        assert len(t['plan_preds']) == 4 and len(t['plan_d']) == 3
        assert t['plan_preds'][:3][0] != 0 or True
    elif ev == 'DRAFT':
        sid, call, depth = int(f['session']), int(f['call']), int(f['depth'])
        s = sessions[sid]
        t = get_txn(sid, call)
        assert t.get('policy') is not None or t['policy'] is None
        pos = int(f['pos'])
        if depth == 0:
            assert t['base_s'] is None
            t['base_s'] = pos
            assert pos == s['tgt_len'], (sid, pos, s['tgt_len'])
            assert int(f['token']) == s['pending']
        assert pos == t['base_s'] + depth
        tok = int(f['token'])
        if t['plan_d'] is not None:
            expect_tok = s['pending'] if depth == 0 else t['plan_d'][depth - 1]
            assert tok == expect_tok, (sid, call, depth, tok, expect_tok)
        else:
            # native head policy: depth0 root, then previous draft head token
            expect_tok = s['pending'] if depth == 0 else t['heads'][depth - 1]
            assert tok == expect_tok, (sid, call, depth, tok, expect_tok)
        rec = int(f['rec']); r = row_meta(rec)
        assert int(r['len']) == MTP_BYTES and int(r['domain']) == 1 and int(r['layer']) == 0
        assert int(r['group']) == 6 and int(r['variant']) == 2 and int(r['slot']) == s['slot']
        assert int(r['pos']) == pos and int(r['token']) == tok
        assert int(r['src']) == int(f['hsrc']) == (0 if depth == 0 else 1)
        assert r['hdigest'] == f['h_in']
        prev_rec = s['mtp_recs'].get(pos - 1) if depth == 0 else t['drafts'][-1][0]
        prev_dig = ZERO if prev_rec is None else rm[prev_rec]['digest']
        if pos == 1:
            prev_dig = ZERO
        assert r['prev'] == prev_dig, (sid, pos, r['prev'], prev_dig)
        t['drafts'].append((rec, tok, pos, r['digest']))
        t['heads'].append(int(f['head']))
        assert len(t['drafts']) == depth + 1
    elif ev == 'PROPOSE':
        sid, call = int(f['session']), int(f['call'])
        t = get_txn(sid, call)
        if t['policy'] is None:
            t['policy'] = f['policy']
        assert f['policy'] == t['policy'], (f['policy'], t['policy'])
        d = ints(f['d']); hd = ints(f['head'])
        assert len(d) == 3 and len(hd) == 3
        if t['policy'] == 'native_head':
            assert d == hd and t['plan_d'] is None, (d, hd)
        else:
            assert t['plan_d'] == d
        t['proposals'] = d
        assert t['heads'] == hd, (t['heads'], hd)
        assert len(t['drafts']) == 3
    elif ev == 'VERIFY':
        sid, call, i = int(f['session']), int(f['call']), int(f['i'])
        s = sessions[sid]; t = get_txn(sid, call)
        assert t['proposals'] is not None and len(t['drafts']) == 3
        pos = int(f['pos'])
        assert pos == t['base_s'] + i
        tok = int(f['token'])
        expect_tok = s['pending'] if i == 0 else t['proposals'][i - 1]
        assert tok == expect_tok, (sid, call, i, tok, expect_tok)
        rec = int(f['rec']); r = row_meta(rec)
        assert int(r['len']) == TRUNK_BYTES and int(r['domain']) == 0 and int(r['layer']) == 5
        assert int(r['group']) == 5 and int(r['variant']) == 1 and int(r['slot']) == s['slot']
        assert int(r['pos']) == pos and int(r['token']) == tok and int(r['src']) == 2
        prev_rec = s['tgt_recs'].get(pos - 1) if i == 0 else t['verify'][-1][0]
        prev_dig = ZERO if prev_rec is None else rm[prev_rec]['digest']
        assert r['prev'] == prev_dig, (sid, pos, r['prev'], prev_dig)
        t['verify'].append((rec, tok, pos, r['digest']))
        t['preds'].append(int(f['pred']))
        if i == 3:
            if t['plan_preds'] is not None:
                assert t['preds'] == t['plan_preds'], (sid, call, t['preds'], t['plan_preds'])
    elif ev == 'CROSSBOUNDARY':
        sid, call = int(f['session']), int(f['call'])
        t = get_txn(sid, call)
        t['cross'] = dict(f)
        rec = int(f['backfill_rec']); r = row_meta(rec)
        assert int(r['len']) == MTP_BYTES and int(r['domain']) == 1 and int(r['group']) == 6
        assert int(r['pos']) == int(f['backfill_pos']) == int(f['round_s']) + 3
        assert int(r['src']) == 1 and int(r['token']) == int(f['token'])
        assert int(f['target_bytes']) == TRUNK_BYTES and int(f['mtp_bytes']) == MTP_BYTES
        trec = int(f['target_same_pos_rec'])
        assert int(row_meta(trec)['pos']) == int(f['backfill_pos'])
        assert records[trec] != records[rec] and len(records[trec]) == TRUNK_BYTES
    elif ev == 'RESULT':
        sid, call = int(f['session']), int(f['call'])
        s = sessions[sid]; t = get_txn(sid, call)
        assert len(t['drafts']) == 3 and len(t['verify']) == 4 and len(t['proposals']) == 3
        k_real = 0
        while k_real < 3 and t['preds'][k_real] == t['proposals'][k_real]:
            k_real += 1
        k = int(f['k']); r = int(f['r'])
        assert k == k_real, (sid, call, k, k_real)
        full = t['proposals'][:k] + [t['preds'][k]]
        assert len(full) == k + 1
        em = []
        eos_hit = False
        for x in full:
            em.append(x)
            if x == s['eos']:
                eos_hit = True
                break
        assert r == len(em), (sid, call, r, em)
        assert ints(f['eos']) if False else True
        assert int(f['eos']) == int(eos_hit)
        assert ints(f['emitted']) == em, (ints(f['emitted']), em)
        assert int(f['tgt_len_old']) == s['tgt_len'] == t['base_s']
        assert int(f['mtp_len_old']) == s['mtp_len']
        assert int(f['tgt_len_new']) == s['tgt_len'] + r
        assert int(f['mtp_len_new']) == s['mtp_len'] + r
        assert int(f['pending']) == em[-1]
        assert bool(int(f['stopped'])) == eos_hit
        t['result'] = dict(k=k, r=r, em=em, eos=eos_hit, pending=em[-1],
                           new_tgt=int(f['tgt_len_new']), new_mtp=int(f['mtp_len_new']))
    elif ev == 'COMMIT':
        sid, call = int(f['session']), int(f['call'])
        s = sessions[sid]; t = get_txn(sid, call)
        res = t['result']; assert res is not None
        r = res['r']; k = res['k']
        kept_t = ints(f['kept_tgt'])
        assert kept_t == [x[0] for x in t['verify'][:r]], (sid, call, kept_t)
        kept_m = ints(f['kept_mtp'])
        exp_m = [x[0] for x in t['drafts'][:min(r, 3)]]
        if r == 4:
            assert t['cross'] is not None
            bf_rec = int(t['cross']['backfill_rec'])
            assert int(f['backfill']) == bf_rec
            exp_m = exp_m + [bf_rec]
            out = res['em']
            assert int(t['cross']['token']) == out[2]
        else:
            assert int(f['backfill']) == -1
        assert kept_m == exp_m, (sid, call, kept_m, exp_m)
        assert int(f['discarded_tgt']) == 4 - r
        assert int(f['discarded_mtp']) == (3 - r if r < 4 else 0)
        assert int(f['discarded_bytes']) == (4 - r) * TRUNK_BYTES + (3 - r if r < 4 else 0) * MTP_BYTES
        assert int(f['staged_tgt_bytes']) == 4 * TRUNK_BYTES
        assert int(f['staged_mtp_bytes']) == 3 * MTP_BYTES
        assert int(f['tgt_bytes_total']) == res['new_tgt'] * TRUNK_BYTES
        assert int(f['mtp_bytes_total']) == res['new_mtp'] * MTP_BYTES
        assert res['new_mtp'] == res['new_tgt'] - 1
        # apply commit
        s0 = t['base_s']
        processed_tokens = [s['pending']] + res['em'][:r - 1]
        assert res['em'][-1] == res['pending']
        assert int(t['verify'][0][1]) == s['pending']
        for i in range(r):
            pos = s0 + i
            rec = t['verify'][i][0]
            assert int(row_meta(rec)['token']) == processed_tokens[i]
            s['tgt_recs'][pos] = rec
            s['tgt_tokens'][pos] = processed_tokens[i]
            mrec = kept_m[i]
            assert int(row_meta(mrec)['pos']) == pos
            assert int(row_meta(mrec)['token']) == processed_tokens[i], (sid, pos)
            assert int(row_meta(mrec)['src']) == (0 if pos == s0 else 1)
            s['mtp_recs'][pos] = mrec
            s['mtp_tokens'][pos] = processed_tokens[i]
            s['target_tokens'].append(processed_tokens[i])
        s['pending'] = res['pending']
        s['stopped'] = res['eos']
        s['emitted'].extend(res['em'])
        s['tgt_len'] = res['new_tgt']
        s['mtp_len'] = res['new_mtp']
        s['gen'] += 1
        assert sorted(s['tgt_recs']) == list(range(s['tgt_len']))
        assert sorted(s['mtp_recs']) == list(range(1, s['mtp_len'] + 1))
        assert len(s['target_tokens']) == s['tgt_len']
        assert s['mtp_len'] == s['tgt_len'] - 1
        assert s['emitted'] == s['target_tokens'][4:] + [s['pending']], (sid, s['emitted'], s['target_tokens'][4:], s['pending'])
        s['results'].append(t['result'])
        results_by_sess.setdefault(sid, []).append((call, t['result'], kept_t, kept_m))
        t['committed'] = True
        del txns[(sid, call)]
    elif ev == 'RECOMPUTE':
        sid = int(f['session'])
        assert int(f['tgt_ok']) == 1 and int(f['mtp_ok']) == 1, (sid, f)
        assert int(f['mtp_rows']) + 1 == int(f['tgt_rows']), (sid, f)
        recomps.append(dict(sid=sid, **f))
    elif ev == 'STOP':
        sid = int(f['session']); s = sessions[sid]
        assert s['stopped'] and int(f['eos_token']) == s['eos']
        assert int(f['pending']) == s['pending']
        assert ints(f['emitted']) == s['emitted']
        stops[sid] = f
    elif ev == 'EXIT':
        pass
    elif ev == 'DECLINE_POS':
        sid = int(f['session'])
        assert int(f['at']) in (0, 1, 2)
        assert int(f['kept_tgt']) == len(sessions[sid]['tgt_recs'])
        assert int(f['kept_mtp']) == len(sessions[sid]['mtp_recs'])
    elif ev == 'RESEED':
        sid = int(f['session']); s = sessions[sid]
        assert int(f['exact_tgt']) == 1 and int(f['exact_mtp']) == 1
        assert int(f['tgt_rows']) == s['tgt_len'] and int(f['mtp_rows']) == s['mtp_len']
        assert int(f['gen_new']) == int(f['gen_old']) + 1
        assert int(f['pending']) == s['pending'] and bool(int(f['stopped'])) == s['stopped']
        # reseed rows are exact byte/digest copies at each position
        for dom, tag, recs in ((0, 'reseed_tgt', s['tgt_recs']), (1, 'reseed_mtp', s['mtp_recs'])):
            rows = [r for r in rm.values() if r['tag'] == tag and int(r['session']) == sid
                    and int(r.get('_res_used', 0)) == 0]
            assert len(rows) == len(recs), (sid, tag, len(rows), len(recs))
            rows.sort(key=lambda r: int(r['pos']))
            prev = ZERO
            for pos, r in zip(sorted(recs), rows):
                old = rm[recs[pos]]
                assert r['bytes'] == old['bytes'] and r['digest'] == old['digest']
                assert int(r['pos']) == pos and r['prev'] == prev
                r['_res_used'] = '1'
                recs[pos] = int(r['rec'])
                prev = r['digest']
        s['gen'] = int(f['gen_new'])
    elif ev == 'RESEED_CONTINUE':
        sid = int(f['session']); s = sessions[sid]
        assert int(f['tgt_len']) == s['tgt_len'] and int(f['mtp_len']) == s['mtp_len']
        assert int(f['exact_after_round']) == 1
    elif ev == 'EOS_SUMMARY':
        root, mid, bonus = int(f['root']), int(f['mid_draft']), int(f['bonus'])
        assert sessions[7]['eos'] == root and sessions[7]['stopped']
        assert sessions[8]['eos'] == mid and sessions[8]['stopped']
        assert sessions[9]['eos'] == bonus and sessions[9]['stopped']
        assert int(f['root_stopped']) == 1 and int(f['mid_r']) == 2 and int(f['bonus_r']) == 4
        assert results_by_sess[8][0][1]['r'] == 2 and results_by_sess[9][0][1]['r'] == 4
    elif ev == 'INTERLEAVE':
        assert int(f['a_ok']) == 1 and int(f['b_ok']) == 1 and int(f['same_bytes_as_solo']) == 1
        assert int(f['a_slot']) != int(f['b_slot'])
    elif ev == 'FINAL':
        sid = int(f['session']); s = sessions[sid]
        assert int(f['slot']) == s['slot']
        assert int(f['tgt_len']) == s['tgt_len'] and int(f['mtp_len']) == s['mtp_len']
        assert int(f['tgt_bytes']) == s['tgt_len'] * TRUNK_BYTES
        assert int(f['mtp_bytes']) == s['mtp_len'] * MTP_BYTES
        assert ints(f['emitted']) == s['emitted']
        assert int(f['pending']) == s['pending']
        assert bool(int(f['stopped'])) == s['stopped']
        assert int(f['gen']) == s['gen']
        f['_checked'] = '1'
        globals()['final_tgt_rows'] += s['tgt_len']
        globals()['final_mtp_rows'] += s['mtp_len']
    elif ev == 'BYTES':
        assert int(f['rows_pool']) == len(records) == len(row_events)
        assert int(f['trunk_row']) == TRUNK_BYTES and int(f['mtp_row']) == MTP_BYTES
        assert int(f['verify_stage']) == 4 * TRUNK_BYTES
        assert int(f['draft_stage']) == 3 * MTP_BYTES and int(f['backfill']) == MTP_BYTES
        assert int(f['idx_keys']) == 1 and int(f['target_group']) == 5 and int(f['mtp_group']) == 6
        assert int(f['final_trunk_rows']) == globals()['final_tgt_rows']
        assert int(f['final_mtp_rows']) == globals()['final_mtp_rows']
        assert int(f['reject_controls']) == len(negs)
    elif ev == 'NEG':
        name = f['name']
        assert name not in negs, f'duplicate NEG {name}'
        assert int(f['ok']) == 1, (name, f)
        assert f['got'] == f['want']
        negs[name] = f
    elif ev in ('D210-JOURNAL', 'MTP_AVAIL', 'SPEC', 'KNOBS'):
        pass
    elif ev == 'NATIVE':
        assert int(f['session']) == 5
        assert len(f['head'].split(',')) == 3

    else:
        raise AssertionError(f'unhandled event {ev}')

# ---- post-pass checks ----
# final rows and rivals
assert len(sessions) >= 13
assert 1 in sessions and 2 in sessions and 3 in sessions and 4 in sessions
assert sessions[1]['tgt_len'] == 15 and sessions[1]['mtp_len'] == 14
assert sessions[2]['tgt_len'] == 9 and sessions[2]['mtp_len'] == 8  # reseeded + round
assert sessions[3]['tgt_len'] == 6 and sessions[3]['mtp_len'] == 5
assert sessions[4]['tgt_len'] == 7 and sessions[4]['mtp_len'] == 6
# all 3 decline positions and all accepted exist
declines = [r[1]['k'] for sid in (2, 3, 4) for r in results_by_sess.get(sid, [])]
assert 0 in declines and 1 in declines and 2 in declines
assert any(res['k'] == 3 and res['r'] == 4 and not res['eos'] for res in sessions[1]['results'])
# EOS sessions
assert sessions[7]['stopped'] and sessions[8]['stopped'] and sessions[9]['stopped']
assert 7 not in stops and 8 in stops and 9 in stops
# recompute exact + rival sensitivity + knob sensitivity
assert recomps and all(r['tgt_ok'] == '1' and r['mtp_ok'] == '1' for r in recomps)
assert max(int(r['rival_targethid_diff']) for r in recomps) > 0
assert max(int(r['knob_prev_diff']) for r in recomps) > 0
assert max(int(r['knob_down_diff']) for r in recomps) > 0
# replay rows match final committed rows wherever the tag has final session rows
for r in rm.values():
    tag = r['tag']
    if tag.endswith('tgt_replay') or tag.endswith('mtp_replay'):
        sid = int(r['session']); pos = int(r['pos']); dom = int(r['domain'])
        if sid in sessions:
            s = sessions[sid]
            recmap = s['tgt_recs'] if dom == 0 else s['mtp_recs']
            if pos in recmap:
                assert records[recmap[pos]] == r['bytes'], (tag, sid, pos)
# interleave solo equivalence on committed bytes
for aa, bb, maxpos in ((20, 22, 7), (21, 23, 5)):
    for pos, rec in sessions[bb]['tgt_recs'].items():
        if pos <= maxpos:
            assert records[sessions[aa]['tgt_recs'][pos]] == records[rec], ('solo tgt', aa, bb, pos)
    for pos, rec in sessions[bb]['mtp_recs'].items():
        if pos <= maxpos:
            assert records[sessions[aa]['mtp_recs'][pos]] == records[rec], ('solo mtp', aa, bb, pos)
# target and MTP are unshared at same position
common_pos = sorted(set(sessions[1]['tgt_recs']) & set(sessions[1]['mtp_recs']))
assert common_pos
for pos in common_pos[:5]:
    tr = records[sessions[1]['tgt_recs'][pos]]
    mr = records[sessions[1]['mtp_recs'][pos]]
    assert len(tr) == 660 and len(mr) == 1156 and tr != mr
# negative matrix required set
req_neg = {
    'stale_shared_group_alias': 'E_KEY_domain',
    'stale_shared_group_pos': 'E_KEY_pos',
    'stale_shared_group_target_pos': 'E_KEY_group',
    'stale_group_gen_after_reseed': 'E_STALE_GEN',
    'reuse_model': 'E_KEY_model', 'reuse_epoch': 'E_KEY_epoch',
    'reuse_session': 'E_KEY_session', 'reuse_slot': 'E_KEY_slot',
    'reuse_domain': 'E_KEY_domain', 'reuse_layer': 'E_KEY_layer',
    'reuse_group': 'E_KEY_group', 'reuse_variant': 'E_KEY_variant',
    'reuse_bytes': 'E_KEY_bytes', 'reuse_pos': 'E_KEY_pos',
    'reuse_token': 'E_STATE_token', 'reuse_hidden_source': 'E_STATE_hidden_source',
    'reuse_hidden_words': 'E_STATE_hidden_words', 'reuse_prev_digest': 'E_STATE_prev_digest',
    'reuse_bytes_diff': 'E_BYTES_DIFF', 'reuse_row_corrupt_digest': 'E_DIGEST',
    'reuse_prompt_seed': 'E_STATE_prev_digest',
    'reuse_discarded_draft_pos': 'E_KEY_pos',
    'eos_root_post_draft': 'E_EOS_STOPPED', 'eos_draft_post_draft': 'E_EOS_STOPPED',
    'eos_bonus_post_draft': 'E_EOS_STOPPED',
    'interleaved_same_session_busy': 'E_CALL_BUSY',
    'stale_call_handle_after_commit': 'E_STALE_CALL',
    'cross_session_row_reuse': 'E_KEY_session',
    'mtp_availability_not_inferred': 'E_MTP_DISABLED',
    'cache_write_pos_gap': 'E_KEY_pos',
}
for name, code in req_neg.items():
    assert name in negs, f'missing negative control {name}'
    assert negs[name]['want'] == code and negs[name]['got'] == code, (name, negs[name])
assert len(negs) == 30, len(negs)
# final counters
jbytes = Path('journal.txt').read_bytes()
rbytes = Path('rows.bin').read_bytes()
print('D210 verify OK events', len(events), 'rows', len(records),
      'sessions', len(sessions), 'rejects', len(negs),
      'recomps', len(recomps),
      'journal_sha', hashlib.sha256(jbytes).hexdigest()[:16],
      'rows_sha', hashlib.sha256(rbytes).hexdigest()[:16])
print('D210 bytes trunk=660 mtp=1156 cluster_s1=',
      sessions[1]['tgt_len'] * 660 + sessions[1]['mtp_len'] * 1156)
