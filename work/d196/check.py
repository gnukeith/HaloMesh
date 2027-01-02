"""D196 oracle: real declarations -> mini container -> exact join words + cache checks."""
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
T, D, R, VOCAB = 6, 64, 3, 128
POISONS = ['canon', 'src-stream0', 'src-conn', 'src-pre', 'src-reverse',
           'swap-eh', 'swap-norms', 'no-hnorm', 'no-enorm', 'global-norm-h',
           'embed-head', 'unshift', 'shift-plus', 'eps-1e-6', 'norm-after-linear',
           'row-shift']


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


def add32(xs):
    s = 0.0
    for v in xs:
        s = f32(s + v)
    return s


def dot(xs, ys):
    return add32(f32(a * b) for a, b in zip(xs, ys, strict=True))


def sigmoid64(x):
    return f32(1.0 / (1.0 + math.exp(-x)))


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
    # M reads only mtp.n_layers from the block; forward semantics/cache flags unbound.
    lc = loader_cpp.read_bytes()
    for missing in (b'norm_strategy', b'fp8_kv_cache', b'target_activation_layers'):
        assert missing not in lc
    # official trunk drops every mtp_ tensor and has no MTP forward body.
    assert official.count(b'mtp') == 2
    assert b'if name.startswith("mtp_")' in official and b'"mtp_": None' in official
    # Target hidden source = last layer's fused readout+norm return, not a raw stream.
    assert b'last_layer.next_wide_reads = lambda:' in official
    assert b'WideRead(self.wide_residual_readout, self.norm)' in official
    assert b'output = block_input[0][0]' in official
    assert b'return self.wide_residual_readout.read_normed(residual_streams, self.norm)' in official
    # Flash declarations: exact MTP census + key shapes, header-only, two shards.
    decl = {}
    shard_of = {}
    for path in sorted((public / 'flash').glob('*-header.bin')):
        blob = path.read_bytes()
        n = struct.unpack('<Q', blob[:8])[0]
        assert len(blob) == 8 + n
        h = json.loads(blob[8:8 + n])
        for name, t in h.items():
            if name == '__metadata__':
                continue
            if name.startswith('mtp') or name in ('tok_embeddings.weight', 'output.weight',
                                                   'norm.weight',
                                                   'wide_residual_readout.read_logit',
                                                   'layers.5.attention_connection.reader.read_logit',
                                                   'layers.5.ffn_connection.reader.read_logit'):
                decl[name] = (t['dtype'], t['shape'], t['data_offsets'])
                shard_of[name] = path.name
    assert len([k for k in decl if k.startswith('mtp')]) == 2072
    assert sum('.experts.' in k for k in decl) == 2048
    assert {shard_of[k] for k in decl if k.startswith('mtp') and '.experts.' not in k and k != 'mtp_layers.0.router_biases'} == \
        {'consolidated-00013-header.bin'}
    assert shard_of['mtp_layers.0.router_biases'] == 'consolidated-00001-header.bin'
    key_shapes = {
        'tok_embeddings.weight': ('BF16', [262144, 5632]),
        'output.weight': ('BF16', [262144, 5632]),
        'norm.weight': ('BF16', [5632]),
        'wide_residual_readout.read_logit': ('BF16', [3]),
        'layers.5.attention_connection.reader.read_logit': ('BF16', [3]),
        'layers.5.ffn_connection.reader.read_logit': ('BF16', [3]),
        'mtp_linear.weight': ('BF16', [5632, 11264]),
        'mtp_norm.weight': ('BF16', [5632]),
        'mtp_norm_e.weight': ('BF16', [5632]),
        'mtp_norm_h.weight': ('BF16', [5632]),
        'mtp_layers.0.attention_norm.weight': ('BF16', [5632]),
        'mtp_layers.0.ffn_norm.weight': ('BF16', [5632]),
        'mtp_layers.0.attention.wq.weight': ('BF16', [8192, 5632]),
        'mtp_layers.0.attention.wk.weight': ('BF16', [256, 5632]),
        'mtp_layers.0.attention.wv.weight': ('BF16', [256, 5632]),
        'mtp_layers.0.attention.wo.weight': ('BF16', [5632, 8192]),
        'mtp_layers.0.attention.indexer.wq_b.weight': ('BF16', [1024, 5632]),
        'mtp_layers.0.attention.indexer.wk.weight': ('BF16', [128, 5632]),
        'mtp_layers.0.attention.indexer.weights_proj.weight': ('BF16', [8, 5632]),
        'mtp_layers.0.attention.indexer.k_norm.weight': ('BF16', [128]),
        'mtp_layers.0.attention.indexer.k_norm.bias': ('BF16', [128]),
        'mtp_layers.0.attention.indexer.q_input_norm.weight': ('BF16', [5632]),
        'mtp_layers.0.attention.indexer.q_input_norm.bias': ('BF16', [5632]),
        'mtp_layers.0.gate.weight': ('BF16', [512, 5632]),
        'mtp_layers.0.router_biases': ('F32', [512]),
        'mtp_layers.0.routed_expert_up_proj.weight': ('BF16', [5632, 1536]),
        'mtp_layers.0.routed_expert_down_proj.weight': ('BF16', [1536, 5632]),
        'mtp_layers.0.routed_expert_norm.weight': ('BF16', [1536]),
        'mtp_layers.0.shared_experts.w1.weight': ('BF16', [7168, 5632]),
        'mtp_layers.0.shared_experts.w2.weight': ('BF16', [5632, 7168]),
        'mtp_layers.0.experts.511.w2.weight_scale': ('U8', [1536, 224]),
    }
    for k, (dt, sh) in key_shapes.items():
        assert decl[k][:2] == (dt, sh), (k, decl[k][:2])
    for k, (dt, sh, (lo, hi)) in decl.items():
        sz = {'BF16': 2, 'F32': 4, 'U8': 1}[dt]
        assert hi > lo and hi - lo == math.prod(sh) * sz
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
    assert p['mtp']['n_layers'] == 1
    Path('mini.json').write_text(json.dumps(p))
    print('decl mtp=2072 glue=24 experts=2048 shards=1,13; mini D=64 pattern=M-M-M*E mtp_depth=3')
    sys.exit()

if sys.argv[2] == 'generate':
    fields = {}
    data = bytearray()
    expected = {
        'tok_embeddings.weight', 'output.weight', 'wide_residual_readout.read_logit',
        'layers.5.attention_connection.reader.read_logit',
        'layers.5.ffn_connection.reader.read_logit', 'norm.weight',
        'layers.5.attention_norm.weight', 'layers.5.ffn_norm.weight',
        'mtp_norm_e.weight', 'mtp_norm_h.weight', 'mtp_norm.weight',
        'mtp_linear.weight', 'mtp_layers.0.attention_norm.weight',
        'mtp_layers.0.ffn_norm.weight', 'mtp_layers.0.router_biases',
    }
    rows = [line.split() for line in Path('entries').read_text().splitlines()]
    rows.sort(key=lambda r: ' F32 ' not in (' ' + ' '.join(r) + ' '))
    rng = random.Random(196)
    for name, dtype, *dims in rows:
        shape = list(map(int, dims))
        n = math.prod(shape)
        assert n > 0 and name not in fields and name != '__metadata__'
        if dtype == 'F32' and len(data) % 4:
            data.extend(bytes(4 - len(data) % 4))
        start = len(data)

        def u(kind):
            if kind == 'emb':
                return [bf16(rng.uniform(-1, 1)) for _ in range(n)]
            if kind == 'head':
                return [bf16(rng.uniform(-1, 1)) for _ in range(n)]
            if kind == 'logit':
                return [bf16(rng.uniform(-1.4, 1.4)) for _ in range(n)]
            if kind == 'gain':
                return [bf16(1 + rng.uniform(-0.55, 0.55)) for _ in range(n)]
            if kind == 'lin':
                out = []
                for i in range(shape[0]):
                    for k in range(shape[1]):
                        bias = 0.02 if k < D else -0.02
                        out.append(bf16(rng.uniform(-0.12, 0.12) + bias))
                return out
            if kind == 'f32':
                return [f32(rng.uniform(-0.2, 0.2)) for _ in range(n)]
            raise AssertionError(kind)

        if name in expected:
            if name == 'tok_embeddings.weight':
                ws = u('emb')
            elif name == 'output.weight':
                ws = u('head')
            elif 'read_logit' in name:
                ws = u('logit')
            elif name == 'mtp_linear.weight':
                ws = u('lin')
            elif name == 'mtp_layers.0.router_biases':
                assert dtype == 'F32' and shape == [8]
                data.extend(array('f', u('f32')).tobytes())
                fields[name] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])
                continue
            else:
                ws = u('gain')
            assert dtype == 'BF16' and len(ws) == n
            data.extend(array('H', ws).tobytes())
        else:
            data.extend(bytes(n * {'BF16': 2, 'F32': 4, 'U8': 1}[dtype]))
        fields[name] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])

    assert set(expected) <= fields.keys()
    assert sum(k.startswith('mtp_') for k in fields) == 56
    hdr = json.dumps(fields).encode()
    hdr += b' ' * (-len(hdr) % 8)
    Path('mini.safetensors').write_bytes(struct.pack('<Q', len(hdr)) + hdr + data)
    tokens = rng.sample(range(VOCAB), T + 2)
    Path('tokens.bin').write_bytes(struct.pack(f'<{T + 2}I', *tokens))
    Path('streams.bin').write_bytes(array('H', [bf16(rng.uniform(-0.01, 0.01))
                                                for _ in range(T * R * D)]).tobytes())
    print('synthetic entries', len(fields), 'payload bytes', len(data), 'tokens', tokens)
    sys.exit()

# ---------------- verify ----------------------------------------------------
assert sys.argv[2] == 'verify'
shard_blob = Path('mini.safetensors').read_bytes()
hlen = struct.unpack('<Q', shard_blob[:8])[0]
hdr = json.loads(shard_blob[8:8 + hlen])
base = 8 + hlen


def W(name):
    meta = hdr[name]
    assert meta['dtype'] == 'BF16'
    lo, hi = meta['data_offsets']
    return list(struct.unpack(f'<{(hi - lo) // 2}H', shard_blob[base + lo:base + hi]))


def f32w(name):
    meta = hdr[name]
    lo, hi = meta['data_offsets']
    assert meta['dtype'] == 'F32' and hi - lo == 32
    return list(struct.unpack('<8f', shard_blob[base + lo:base + hi]))


embed = W('tok_embeddings.weight')
head = W('output.weight')
lin = W('mtp_linear.weight')
readout_logit = W('wide_residual_readout.read_logit')
conn_logit = W('layers.5.attention_connection.reader.read_logit')
norm_w = W('norm.weight')
ne_w = W('mtp_norm_e.weight')
nh_w = W('mtp_norm_h.weight')
head_norm_w = W('mtp_norm.weight')
attn_norm = W('mtp_layers.0.attention_norm.weight')
ffn_norm = W('mtp_layers.0.ffn_norm.weight')
rbias = f32w('mtp_layers.0.router_biases')
tokens = list(struct.unpack(f'<{T + 2}I', Path('tokens.bin').read_bytes()))
streams = list(array('H', Path('streams.bin').read_bytes()))
assert len(streams) == T * R * D and len(set(tokens)) == T + 2
assert ne_w != nh_w and ne_w != norm_w and head_norm_w != norm_w
assert embed[:D] != head[:D] and lin[:2 * D] != lin[D:2 * D + D]


def rmsnorm(x, w, eps):
    v = add32(f32(expand(z) * expand(z)) for z in x)
    v = f32(v / float(D))
    r = f32(1.0 / math.sqrt(v + eps))
    return [bf16(f32(expand(z) * r) * expand(wj)) for z, wj in zip(x, w, strict=True)]


def read_norm(p):
    lg = conn_logit if p == 'src-conn' else readout_logit
    eps = f32(1e-6) if p == 'eps-1e-6' else f32(1e-5)
    factor = [expand(bf16(sigmoid64(expand(z)))) for z in lg]
    out = []
    for t in range(T):
        mix = []
        for j in range(D):
            if p == 'src-stream0':
                acc = expand(streams[(t * R) * D + j])
            else:
                acc = 0.0
                for k in range(R):
                    src = R - 1 - k if p == 'src-reverse' else k
                    acc = f32(acc + f32(factor[k] * expand(streams[(t * R + src) * D + j])))
            mix.append(bf16(acc))
        if p == 'src-pre':
            out.append(mix)
            continue
        v = add32(f32(expand(z) * expand(z)) for z in mix)
        v = f32(v / float(D))
        r = f32(1.0 / math.sqrt(v + eps))
        out.append([bf16(f32(expand(z) * r) * expand(w)) for z, w in zip(mix, norm_w, strict=True)])
    return out


def run(p):
    hs = read_norm(p)
    eps = f32(1e-6) if p == 'eps-1e-6' else f32(1e-5)
    tab = head if p == 'embed-head' else embed
    recs = []
    for j in range(T):
        tid = tokens[j] if p == 'unshift' else (tokens[j + 2] if p == 'shift-plus' else tokens[j + 1])
        e = tab[tid * D:(tid + 1) * D]
        h = hs[j]
        we = nh_w if p == 'swap-norms' else ne_w
        wh = ne_w if p == 'swap-norms' else (norm_w if p == 'global-norm-h' else nh_w)
        ne = e if p == 'no-enorm' else rmsnorm(e, we, eps)
        nh = h if p == 'no-hnorm' else rmsnorm(h, wh, eps)
        if p == 'norm-after-linear':
            z = e + h
        elif p == 'swap-eh':
            z = nh + ne
        else:
            z = ne + nh
        y = []
        for i in range(D):
            row = (i + 1) % D if p == 'row-shift' else i
            y.append(bf16(dot([expand(z[k]) for k in range(2 * D)],
                              [expand(w) for w in lin[row * 2 * D:(row + 1) * 2 * D]])))
        if p == 'norm-after-linear':
            y = rmsnorm(y, head_norm_w, eps)
        recs.append((j + 1, h, e, ne, nh, y))
    return recs


def pack(rs):
    b = bytearray()
    for pos, *arrs in rs:
        b.extend(struct.pack('<I', pos))
        for a in arrs:
            b.extend(array('H', a).tobytes())
    return bytes(b)


def unpack(path):
    blob = Path(path).read_bytes()
    assert len(blob) == T * (4 + 10 * D), (path, len(blob))
    out, off = [], 0
    for _ in range(T):
        (pos,) = struct.unpack_from('<I', blob, off)
        off += 4
        arrs = []
        for _ in range(5):
            arrs.append(list(struct.unpack_from(f'<{D}H', blob, off)))
            off += 2 * D
        out.append((pos, *arrs))
    return out


canon = run('canon')
actual = unpack('join.bin')
assert actual == canon, 'canonical bytes mismatch'
print('canon bytes', len(pack(canon)), 'sha256', hashlib.sha256(pack(canon)).hexdigest())
for p in POISONS[1:]:
    exp = run(p)
    got = unpack(f'join_{p}.bin')
    assert got == exp, f'{p} oracle mismatch'
    # diff columns: pos, h, e, ne, nh, y; words changed out of 6*64=384
    dh, de, dne, dnh, dy = [
        sum(a != b for j in range(T)
            for a, b in zip(exp[j][k], canon[j][k], strict=True))
        for k in range(1, 6)]
    total = dh + de + dne + dnh + dy
    assert total > 0, p
    if p in ('src-stream0', 'src-conn', 'src-pre', 'src-reverse'):
        assert dh > 0 and dy > 0, (p, dh, dy)
    if p in ('unshift', 'shift-plus'):
        assert dh == 0 and de > 0 and dy > 0, (p, dh, de, dy)
    if p == 'swap-eh':
        assert (dh, de, dne, dnh) == (0, 0, 0, 0) and dy > 0
    if p == 'row-shift':
        assert (dh, de, dne, dnh) == (0, 0, 0, 0) and dy > 0
    if p == 'global-norm-h':
        assert dne == 0 and dnh > 0 and dy > 0
    print(f'poison {p:17s} changed h={dh:3d} e={de:3d} ne={dne:3d} nh={dnh:3d} y={dy:3d} total={total}')

# fixture cache table must have printed every required seam line
log = Path('fixture.out').read_text()
if Path('audit.out').exists():
    log = Path('audit.out').read_text() + log
need = [
    'cache canonical unique ', 'collisions 0',
    'cache bug regex-layer', 'alias=1',
    'cache bug op-only', 'alias=1',
    'cache bug raw-binding-layer', 'alias=1',
    'cache bug sharing-null-default-full', 'alias=1',
    'cache pos target[0..5] mtp[1..6] overlap=5 domain-separated=1',
    'future-leak=1', 'cache variant fp8_kv target=1 mtp=0 row_bytes target=660 mtp=1156 differ=1',
    'cache alias reject target5=1 target0=1 variant-match=1',
    'share scan mtp-resid=0 mtp-shortcut=0 target5-resid=6 target5-shortcut=2',
    'share op-ambiguous', 'mtp-name=mtp_layers.0.attention.wk.weight',
    'share allowed embed=tok_embeddings head=output own-norms=3',
    'next group=6 attn_norm=1', 'experts=32',
    'audit expected=77432 groups=56 mtp_tensors=2072 glue=4 layer=20 experts=2048',
]
for s in need:
    assert s in log, s
print('cache/key lines verified:', len(need), 'router_bias[0]=', f'{rbias[0]:.4f}',
      'attn_norm[0]=', f'{expand(attn_norm[0]):.4f}', 'ffn_norm[0]=', f'{expand(ffn_norm[0]):.4f}')
