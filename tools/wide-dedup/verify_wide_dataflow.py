#!/usr/bin/env python3
"""ISA dataflow audit for the HALO-28 wide-dedup gfx1151 kernels.

Parses llvm-objdump disassembly of the compiled gfx1151 device ELF and proves,
per project kernel, the arithmetic order and weight-reuse structure required by
HALO-19 wide-dedup-design.md:

  * 64 live-row job sites per project kernel; each site is
      fmac(acc, w.scale, mul(x.scale, ((p0+p1)+(p2+p3))))
    with 16 fdot2 ops grouped into 4 chains of 4 (pairs j%4, ascending) and
    the exact (p0+p1)/(p2+p3) tree; p0..p3 zero-initialised.
  * activation pairs come from ds_load_2addr groups matching the site's
    ds_load_b32 scale group; 16 distinct pair indices 0..15 per site.
  * one weight decode block per z-loop iteration defines 16 weight registers
    once; every site consumes the same 16 registers (64 uses each, 1024 total).
  * sum_wave butterfly order: 32-lane = xor16, xor8, xor4, xor2, xor1;
    8-lane = xor4, xor2, xor1, 64 sites per First/W2 kernel.
  * reduce kernel: 6-step ascending-slot loop + shared-last add + FP32 store.
  * no FP64 instructions in the device code.

Exit status is non-zero on any failed check.
"""
import re
import sys
from collections import Counter, defaultdict

VREG = re.compile(r'^v\d+$')
SREG = re.compile(r'^s\d+$')


def parse_operands(text):
    """Return (op, regs, info) for one (possibly dual-split) instruction text."""
    toks = text.split()
    if not toks:
        return '', [], {}
    op = toks[0]
    info = {}
    rest = text[len(op):].strip()
    if op.startswith('ds_load_2addr'):
        m = re.search(r'offset0:(-?\d+)', rest)
        info['offset0'] = int(m.group(1)) if m else 0
        m = re.search(r'offset1:(-?\d+)', rest)
        info['offset1'] = int(m.group(1)) if m else 1
    elif op.startswith('ds_load_b32'):
        m = re.search(r'offset:(-?\d+)', rest)
        info['offset'] = int(m.group(1)) if m else 0
    head = re.split(r'\b(?:offset|quad_perm|row_mask|bank_mask|op_sel|instid|instskip|slc|dlc|glc|sc0|sc1|th)\b',
                    rest)[0]
    regs = []
    for tok in re.split(r'[\s,]+', head.strip()):
        if not tok:
            continue
        m = re.match(r'^v\[(\d+):(\d+)\]$', tok)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if b >= a:
                regs.extend('v%d' % i for i in range(a, b + 1))
            else:
                regs.extend(['v%d' % a, 'v%d' % b])
            continue
        m = re.match(r'^s\[(\d+):(\d+)\]$', tok)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if b >= a:
                regs.extend('s%d' % i for i in range(a, b + 1))
            else:
                regs.extend(['s%d' % a, 's%d' % b])
            continue
        m = re.match(r'^(v\d+)(\.[hl])$', tok)
        if m:
            regs.append(m.group(1))
            continue
        if VREG.match(tok) or SREG.match(tok) or tok.startswith('vcc') or tok.startswith('exec'):
            regs.append(tok)
        elif tok.startswith('0x') or re.fullmatch(r'-?\d+', tok) or tok.startswith('-v') or tok.startswith('-s'):
            regs.append(tok)
        elif tok == 'null':
            regs.append(tok)
    return op, regs, info


def parse_dis(path):
    lines = open(path).read().splitlines()
    headers = []
    for i, l in enumerate(lines):
        m = re.match(r'^([0-9A-Fa-f]{16}) <(.*)>:$', l)
        if m:
            headers.append((i, int(m.group(1), 16), m.group(2)))
    headers.append((len(lines), 0, 'END'))
    funcs = []
    for hi in range(len(headers) - 1):
        s, base, name = headers[hi]
        e = headers[hi + 1][0]
        raw = []
        for l in lines[s + 1:e]:
            m = re.match(r'\s*(.*?)\s*//\s*([0-9A-Fa-f]+):\s*(.*)$', l)
            if not m:
                continue
            raw.append((int(m.group(2), 16), m.group(1).strip(), m.group(3)))
        ops = []
        for addr, text, rest in raw:
            parts = [p.strip() for p in text.split('::')]
            branch_tgt = None
            is_branch = False
            is_uncond = False
            if len(parts) == 1 and ('s_branch' in text or 's_cbranch' in text):
                is_branch = True
                is_uncond = text.startswith('s_branch')
                mm = re.search(r'<[^>]*\+0x([0-9A-Fa-f]+)>', rest)
                if mm:
                    branch_tgt = base + int(mm.group(1), 16)
                elif re.search(r'<', rest):
                    branch_tgt = base
            for part in parts:
                op, regs, info = parse_operands(part)
                if not op:
                    continue
                ops.append({
                    'addr': addr,
                    'text': part,
                    'op': op,
                    'regs': regs,
                    'info': info,
                    'branch': is_branch if len(parts) == 1 else False,
                    'uncond': is_uncond if len(parts) == 1 else False,
                    'target': branch_tgt if len(parts) == 1 else None,
                })
        funcs.append({'name': name, 'base': base, 'ops': ops})
    return funcs


def dest_regs(op):
    opname = op['op']
    regs = op['regs']
    if not regs:
        return []
    if opname.startswith('ds_load_2addr'):
        return regs[:2]
    if opname.startswith('ds_load_b32'):
        return regs[:1]
    if opname.startswith(('s_cbranch', 's_branch', 's_endpgm', 's_trap', 's_barrier', 's_waitcnt',
                          's_delay', 's_nop', 's_clause', 's_code_end')):
        return []
    if regs[0] == 'null':
        return []
    if VREG.match(regs[0]) or SREG.match(regs[0]):
        return [regs[0]]
    return []


class Kernel:
    def __init__(self, func):
        self.func = func
        self.name = func['name']
        self.base = func['base']
        self.ops = func['ops']
        self.addr_to_idx = {}
        for i, op in enumerate(self.ops):
            self.addr_to_idx.setdefault(op['addr'], i)
        self._build_defs()
        self._build_cfg()

    def _build_defs(self):
        self.defs = []
        self.def_of = {}
        for i, op in enumerate(self.ops):
            ds = dest_regs(op)
            self.defs.append(ds)
            for r in ds:
                self.def_of.setdefault(r, []).append(i)

    def _build_cfg(self):
        n = len(self.ops)
        leaders = {0}
        for i, op in enumerate(self.ops):
            if op['branch']:
                if i + 1 < n:
                    leaders.add(i + 1)
                if op['target'] is not None and op['target'] in self.addr_to_idx:
                    leaders.add(self.addr_to_idx[op['target']])
            if op['op'] in ('s_endpgm', 's_trap'):
                if i + 1 < n:
                    leaders.add(i + 1)
        leaders = sorted(leaders)
        self.blocks = []
        self.op_block = [0] * n
        for bi, start in enumerate(leaders):
            end = leaders[bi + 1] if bi + 1 < len(leaders) else n
            self.blocks.append({'id': bi, 'start': start, 'end': end, 'succ': [], 'pred': []})
            for i in range(start, end):
                self.op_block[i] = bi
        for b in self.blocks:
            last = self.ops[b['end'] - 1]
            succ = []
            if last['branch']:
                if last['target'] is not None and last['target'] in self.addr_to_idx:
                    tgt_block = self.op_block[self.addr_to_idx[last['target']]]
                    if tgt_block not in succ:
                        succ.append(tgt_block)
                if not last['uncond'] and b['end'] < n:
                    ft = self.op_block[b['end']]
                    if ft not in succ:
                        succ.append(ft)
            elif last['op'] not in ('s_endpgm', 's_trap'):
                if b['end'] < n:
                    succ.append(self.op_block[b['end']])
            b['succ'] = succ
        for b in self.blocks:
            for s in b['succ']:
                self.blocks[s]['pred'].append(b['id'])
        self.last_def_in_block = []
        for b in self.blocks:
            ld = {}
            for i in range(b['start'], b['end']):
                for r in self.defs[i]:
                    ld[r] = i
            self.last_def_in_block.append(ld)
        self._rd_cache = {}

    def reaching_def(self, idx, reg):
        key = (idx, reg)
        if key in self._rd_cache:
            return self._rd_cache[key]
        b = self.blocks[self.op_block[idx]]
        res = None
        for j in range(idx - 1, b['start'] - 1, -1):
            if reg in self.defs[j]:
                res = frozenset([j])
                break
        if res is None:
            seen = {b['id']}
            queue = [b['id']]
            found = set()
            while queue:
                bb = queue.pop(0)
                for p in self.blocks[bb]['pred']:
                    if p in seen:
                        continue
                    seen.add(p)
                    ld = self.last_def_in_block[p].get(reg)
                    if ld is not None:
                        found.add(ld)
                    else:
                        queue.append(p)
            res = frozenset(found)
        self._rd_cache[key] = res
        return res

    def one_def(self, idx, reg):
        s = self.reaching_def(idx, reg)
        if len(s) == 1:
            return next(iter(s))
        return None

    def defs_of(self, idx, reg):
        return sorted(self.reaching_def(idx, reg))


def is_hex_imm(tok):
    return tok is not None and tok.startswith('0x')


def make_helpers(k):
    zero_cache = {}

    def is_zero_def(idx, depth=0):
        if idx is None or depth > 6:
            return False
        key = (idx, depth)
        if key in zero_cache:
            return zero_cache[key]
        op = k.ops[idx]
        o = op['op']
        regs = op['regs']
        res = False
        if o in ('v_mov_b32_e32', 'v_dual_mov_b32', 'v_mov_b32'):
            if len(regs) >= 2:
                src = regs[1]
                if src == '0':
                    res = True
                elif VREG.match(src):
                    ds = k.reaching_def(idx, src)
                    if ds:
                        has_zero = False
                        ok = True
                        for d in ds:
                            if is_zero_def(d, depth + 1):
                                has_zero = True
                            elif k.ops[d]['op'] == 'global_atomic_cmpswap_b32':
                                pass
                            else:
                                ok = False
                        res = ok and has_zero
        zero_cache[key] = res
        return res

    def is_zero_mov(idx):
        op = k.ops[idx]
        return op['op'] in ('v_mov_b32_e32', 'v_dual_mov_b32', 'v_mov_b32') and is_zero_def(idx)

    def base_offset(idx, reg, depth=0):
        if depth > 8:
            return None
        s = k.reaching_def(idx, reg)
        offs = set()
        for d in s:
            op = k.ops[d]
            o = op['op']
            regs = op['regs']
            if o.startswith('v_add_nc_u32') or o.startswith('v_dual_add_nc_u32'):
                if len(regs) >= 3:
                    a, b = regs[1], regs[2]
                    if is_hex_imm(a) and VREG.match(b):
                        bo = base_offset(d, b, depth + 1)
                        offs.add(None if bo is None else int(a, 16) + bo)
                    elif is_hex_imm(b) and VREG.match(a):
                        bo = base_offset(d, a, depth + 1)
                        offs.add(None if bo is None else int(b, 16) + bo)
                    elif a.startswith('-0x') and VREG.match(b):
                        bo = base_offset(d, b, depth + 1)
                        offs.add(None if bo is None else -int(a[3:], 16) + bo)
                    elif b.startswith('-0x') and VREG.match(a):
                        bo = base_offset(d, a, depth + 1)
                        offs.add(None if bo is None else -int(b[3:], 16) + bo)
                    else:
                        return None
                else:
                    return None
            elif o.startswith(('v_mul_u32_u24', 'v_lshlrev', 'v_lshrrev', 'v_mov_b32', 'v_dual_mov_b32',
                               'v_mad_u64_u32', 'v_or_b32', 'v_lshl_or_b32', 'v_lshl_add_u32')):
                offs.add(0)
            else:
                return None
        if len(offs) == 1:
            return next(iter(offs))
        return None

    def pair_prov(idx, reg):
        d = k.one_def(idx, reg)
        if d is None:
            return None
        op = k.ops[d]
        if not op['op'].startswith('ds_load_2addr_b32'):
            return None
        regs = op['regs']
        if len(regs) < 3:
            return None
        bo = base_offset(d, regs[2])
        if bo is None or bo % 4:
            return None
        off = op['info']['offset0'] if reg == regs[0] else op['info']['offset1']
        ad = bo // 4 + off
        return (d, ad // 17, ad % 17)

    def scale_prov(idx, reg):
        d = k.one_def(idx, reg)
        if d is None:
            return None
        op = k.ops[d]
        if not op['op'].startswith('ds_load_b32') or len(op['regs']) < 2:
            return None
        bo = base_offset(d, op['regs'][1])
        if bo is None:
            return None
        tot = bo + op['info']['offset']
        if tot % 68 != 64:
            return None
        return (d, tot // 68)

    return is_zero_def, is_zero_mov, base_offset, pair_prov, scale_prov


CHAIN_SETS = [frozenset([0, 4, 8, 12]), frozenset([1, 5, 9, 13]),
              frozenset([2, 6, 10, 14]), frozenset([3, 7, 11, 15])]


def analyze_project(k, label):
    is_zero_def, is_zero_mov, base_offset, pair_prov, scale_prov = make_helpers(k)
    fails = []
    sites = []
    for i, op in enumerate(k.ops):
        if op['op'] not in ('v_fmac_f32_e32', 'v_fma_f32'):
            continue
        regs = op['regs']
        if op['op'] == 'v_fmac_f32_e32':
            if len(regs) < 3:
                continue
            acc, wsc, t = regs[0], regs[1], regs[2]
        else:
            if len(regs) < 4 or regs[3] != regs[0]:
                continue
            acc, wsc, t = regs[0], regs[1], regs[2]
        if not VREG.match(t):
            continue
        md = k.one_def(i, t)
        if md is None:
            continue
        mop = k.ops[md]
        if mop['op'] not in ('v_mul_f32_e32', 'v_mul_f32') or len(mop['regs']) < 3:
            continue
        sc = None
        tree = None
        for x in (mop['regs'][1], mop['regs'][2]):
            sp = scale_prov(md, x)
            if sp is not None:
                sc = sp
            else:
                tree = x
        if sc is None or tree is None:
            continue
        sites.append({'i': i, 'acc': acc, 'wsc': wsc, 't': t, 'md': md, 'sc': sc, 'tree': tree})
    if len(sites) != 64:
        fails.append('%s: expected 64 job accumulation sites, found %d' % (label, len(sites)))
        return fails, {}

    weight_regs = Counter()
    weight_defs = {}
    weight_def_regs = defaultdict(set)
    wsc_defs = Counter()
    used_dot2 = set()
    used_pair_loads = set()
    used_scale_loads = set()
    site_accs = []
    groups = Counter()
    fmac_ops = Counter()
    for s in sites:
        i, acc, wsc, t, md, sc, tree = (s[x] for x in ('i', 'acc', 'wsc', 't', 'md', 'sc', 'tree'))
        site_accs.append(acc)
        fmac_ops[k.ops[i]['op']] += 1
        # weight scale reaching def
        wd = k.reaching_def(i, wsc)
        non = [d for d in wd if not is_zero_mov(d)]
        if len(non) != 1:
            fails.append('%s: site %x wscale defs %s' % (label, k.ops[i]['addr'], non))
            continue
        wsc_defs[non[0]] += 1
        # tree
        td = k.one_def(md, tree)
        if td is None or k.ops[td]['op'] != 'v_add_f32_e32' or len(k.ops[td]['regs']) < 3:
            fails.append('%s: site %x tree add missing' % (label, k.ops[i]['addr']))
            continue
        top = k.ops[td]
        x, y = top['regs'][1], top['regs'][2]
        leaf_groups = []
        leaves = []
        ok = True
        for z in (x, y):
            pd = k.one_def(td, z)
            if pd is None or k.ops[pd]['op'] not in ('v_dual_add_f32', 'v_add_f32_e32'):
                fails.append('%s: site %x pair add missing for %s' % (label, k.ops[i]['addr'], z))
                ok = False
                break
            pop = k.ops[pd]
            if len(pop['regs']) < 3:
                ok = False
                break
            leaf_groups.append((pop['regs'][1], pop['regs'][2]))
            leaves.extend([pop['regs'][1], pop['regs'][2]])
        if not ok:
            continue
        if len(set(leaves)) != 4:
            fails.append('%s: site %x leaves not 4 distinct regs %s' % (label, k.ops[i]['addr'], leaves))
            continue
        chain_sets = []
        chain_wregs = []
        site_ok = True
        for ar in leaves:
            ops = []
            cur = td
            while True:
                d = k.one_def(cur, ar)
                if d is None:
                    fails.append('%s: site %x chain ambiguous/undef for %s' % (label, k.ops[i]['addr'], ar))
                    site_ok = False
                    break
                o = k.ops[d]['op']
                if 'dot2acc' in o:
                    ops.append(d)
                    cur = d
                    if len(ops) > 4:
                        break
                elif is_zero_mov(d):
                    break
                else:
                    fails.append('%s: site %x unexpected chain op %s' % (label, k.ops[i]['addr'], k.ops[d]['text']))
                    site_ok = False
                    break
            if not site_ok:
                break
            if len(ops) != 4:
                fails.append('%s: site %x chain len %d' % (label, k.ops[i]['addr'], len(ops)))
                site_ok = False
                break
            ops = list(reversed(ops))
            ps = []
            grps = set()
            wregs_here = []
            for d in ops:
                used_dot2.add(d)
                dop = k.ops[d]
                if len(dop['regs']) < 3:
                    site_ok = False
                    break
                srcs = dop['regs'][1:3]
                act = [r for r in srcs if pair_prov(d, r) is not None]
                wt = [r for r in srcs if pair_prov(d, r) is None]
                if len(act) != 1 or len(wt) != 1:
                    fails.append('%s: site %x dot2 srcs %s' % (label, k.ops[i]['addr'], dop['text']))
                    site_ok = False
                    break
                pp = pair_prov(d, act[0])
                used_pair_loads.add(pp[0])
                ps.append(pp[2])
                grps.add(pp[1])
                wregs_here.append(wt[0])
            if not site_ok:
                break
            if len(set(grps)) != 1 or next(iter(grps)) != sc[1]:
                fails.append('%s: site %x group mismatch pairs %s scale %s' % (label, k.ops[i]['addr'], grps, sc))
                site_ok = False
                break
            if ps != sorted(ps) or frozenset(ps) not in CHAIN_SETS:
                fails.append('%s: site %x chain pairs %s' % (label, k.ops[i]['addr'], ps))
                site_ok = False
                break
            chain_sets.append(frozenset(ps))
            chain_wregs.extend(wregs_here)
        if not site_ok:
            continue
        if len(set(chain_sets)) != 4:
            fails.append('%s: site %x duplicate chain sets' % (label, k.ops[i]['addr']))
            continue
        # tree pairing: first add pairs chain sets {S0,S1}, second {S2,S3}
        def sets_of_pair(pair_regs):
            out = []
            for r in pair_regs:
                pd = k.one_def(td, r)
                if pd is None:
                    return None
                out.append(pd)
            # find chain set for each leaf reg via chain_sets order: leaves order matches
            return out
        # map leaf reg -> chain set
        leaf_to_set = {}
        idx_leaf = 0
        # rebuild per-leaf chain sets in leaves order
        leaf_chain_sets = []
        for ar in leaves:
            ops = []
            cur = td
            while True:
                d = k.one_def(cur, ar)
                if d is None or 'dot2acc' not in k.ops[d]['op']:
                    break
                ops.append(d)
                cur = d
                if len(ops) > 4:
                    break
            ops = list(reversed(ops))
            ps = []
            for d in ops:
                dop = k.ops[d]
                act = [r for r in dop['regs'][1:3] if pair_prov(d, r) is not None]
                ps.append(pair_prov(d, act[0])[2])
            leaf_chain_sets.append(frozenset(ps))
        xsets = frozenset([leaf_chain_sets[0], leaf_chain_sets[1]])
        ysets = frozenset([leaf_chain_sets[2], leaf_chain_sets[3]])
        expected_pairing = frozenset([CHAIN_SETS[0], CHAIN_SETS[1]])
        expected_pairing2 = frozenset([CHAIN_SETS[2], CHAIN_SETS[3]])
        if not ((xsets == expected_pairing and ysets == expected_pairing2) or
                (xsets == expected_pairing2 and ysets == expected_pairing)):
            fails.append('%s: site %x tree pairing %s / %s' % (label, k.ops[i]['addr'], xsets, ysets))
            continue
        # weight operands provenance
        for w in chain_wregs:
            weight_regs[w] += 1
            ds = k.reaching_def(i, w)
            non = [d for d in ds if not is_zero_mov(d)]
            if len(non) != 1:
                fails.append('%s: site %x weight %s defs %s' % (label, k.ops[i]['addr'], w, non))
                continue
            d = non[0]
            if k.ops[d]['op'].startswith(('ds_load', 'global_load', 'flat_load')):
                fails.append('%s: site %x weight %s from load %s' % (label, k.ops[i]['addr'], w, k.ops[d]['text']))
                continue
            weight_defs[w] = d
            weight_def_regs[d].add(w)
        groups[sc[1]] += 1

    if len(weight_regs) != 16:
        fails.append('%s: expected 16 weight regs, found %d' % (label, len(weight_regs)))
    if any(c != 64 for c in weight_regs.values()):
        fails.append('%s: weight reg use counts %s' % (label, sorted(set(weight_regs.values()))))
    if len(weight_defs) != 16 or len(set(weight_defs.values())) != 16:
        fails.append('%s: expected 16 distinct weight defs, got regs=%d defs=%d' %
                     (label, len(weight_defs), len(set(weight_defs.values()))))
    if any(len(v) != 1 for v in weight_def_regs.values()):
        fails.append('%s: weight def defines multiple regs' % label)
    if len({k.op_block[d] for d in set(weight_defs.values())}) != 1:
        fails.append('%s: weight decode defs not in one basic block' % label)
    if len(wsc_defs) != 1 or list(wsc_defs.values())[0] != 64:
        fails.append('%s: wscale defs not unique across 64 sites: %s' %
                     (label, [(hex(k.ops[d]['addr']), c) for d, c in wsc_defs.items()]))
    all_dot2 = {i for i, op in enumerate(k.ops) if 'dot2acc' in op['op']}
    if used_dot2 != all_dot2:
        fails.append('%s: dot2 ops not fully accounted: used %d of %d' % (label, len(used_dot2), len(all_dot2)))
    if len(used_dot2) != 1024:
        fails.append('%s: expected 1024 dot2 ops, used %d' % (label, len(used_dot2)))
    all_pair_loads = {i for i, op in enumerate(k.ops) if op['op'].startswith('ds_load_2addr_b32')}
    if used_pair_loads != all_pair_loads:
        fails.append('%s: ds_load_2addr not fully accounted: used %d of %d' %
                     (label, len(used_pair_loads), len(all_pair_loads)))
    if len(used_pair_loads) != 512:
        fails.append('%s: expected 512 activation pair loads, used %d' % (label, len(used_pair_loads)))

    # main loop containment and weight decode placement
    addrs = [k.ops[s['i']]['addr'] for s in sites]
    lo, hi = min(addrs), max(addrs)
    cands = []
    for op in k.ops:
        if op['branch'] and op['uncond'] and op['target'] is not None and op['target'] < op['addr']:
            if op['target'] <= lo and op['addr'] >= hi:
                cands.append((op['addr'] - op['target'], op['target'], op['addr']))
    cands.sort()
    loop = cands[0] if cands else None
    if loop is None:
        fails.append('%s: no loop contains all sites' % label)
    else:
        _, ltgt, lback = loop
        wdef_addrs = [k.ops[d]['addr'] for d in set(weight_defs.values())]
        wsc_addr = k.ops[next(iter(wsc_defs))]['addr'] if wsc_defs else None
        for a in wdef_addrs + ([wsc_addr] if wsc_addr is not None else []):
            if not (ltgt <= a <= lback):
                fails.append('%s: weight decode %x outside main loop [%x,%x]' % (label, a, ltgt, lback))
        # inner loops containing weight defs?
        for op in k.ops:
            if op['branch'] and op['uncond'] and op['target'] is not None and op['target'] < op['addr']:
                if (op['target'], op['addr']) == (ltgt, lback):
                    continue
                if op['target'] >= ltgt and op['addr'] <= lback:
                    for a in wdef_addrs + ([wsc_addr] if wsc_addr is not None else []):
                        if op['target'] <= a <= op['addr']:
                            fails.append('%s: weight decode %x inside inner loop [%x,%x]' %
                                         (label, a, op['target'], op['addr']))
        loop_loads = Counter()
        for op in k.ops:
            if ltgt <= op['addr'] <= lback and ('load' in op['op'] or 'store' in op['op']) and \
               not op['op'].startswith('ds_load'):
                loop_loads[op['op']] += 1
        expect_b128 = 2 if 'ELb1E' in label else 1
        if loop_loads.get('flat_load_b128', 0) != expect_b128:
            fails.append('%s: expected %d flat_load_b128 weight load(s) in loop, got %s' %
                         (label, expect_b128, dict(loop_loads)))
        if loop_loads.get('flat_load_d16_u8', 0) != 1:
            fails.append('%s: expected 1 flat_load_d16_u8 weight scale load in loop, got %s' %
                         (label, dict(loop_loads)))
    info = {
        'sites': len(sites),
        'fmac_ops': dict(fmac_ops),
        'weight_regs': len(weight_regs),
        'weight_defs': len(set(weight_defs.values())),
        'weight_def_opcodes': dict(Counter(k.ops[d]['op'] for d in set(weight_defs.values()))),
        'weight_def_blocks': len({k.op_block[d] for d in set(weight_defs.values())}),
        'wsc_def': k.ops[next(iter(wsc_defs))]['text'] if wsc_defs else None,
        'groups': dict(groups),
        'loop': (hex(loop[1]), hex(loop[2])) if loop else None,
        'loop_loads': dict(loop_loads) if loop else None,
        'site_accs': set(site_accs),
    }
    return fails, info


def analyze_sum_wave(k, label, lanes, site_accs):
    fails = []
    ops = k.ops
    skip = ('s_delay_alu', 's_waitcnt', 's_clause', 's_nop')
    def next_real(j):
        j += 1
        while j < len(ops) and ops[j]['op'] in skip:
            j += 1
        return j

    if lanes == 32:
        perms = [i for i, op in enumerate(ops) if op['op'].startswith('v_permlanex16')]
        if len(perms) != 65:
            fails.append('%s: expected 65 permlanex16 (64 sum_wave + 1 maximum), found %d' % (label, len(perms)))
        sw_sites = []
        max_sites = 0
        for i in perms:
            op = ops[i]
            if '0xfedcba98' not in op['text'] or 'op_sel:[0,1]' not in op['text']:
                fails.append('%s: permlanex16 %x bad selector %s' % (label, op['addr'], op['text']))
                continue
            if len(op['regs']) < 3:
                fails.append('%s: permlanex16 %x operands' % (label, op['addr']))
                continue
            dest, x, sreg = op['regs'][0], op['regs'][1], op['regs'][2]
            sd = k.one_def(i, sreg)
            if sd is None or '0x76543210' not in ops[sd]['text']:
                fails.append('%s: permlanex16 %x perm_lo def %s' %
                             (label, op['addr'], ops[sd]['text'] if sd is not None else None))
            j = next_real(i)
            if j >= len(ops):
                continue
            if ops[j]['op'] == 'v_add_f32_e32':
                r1op = ops[j]
                if len(r1op['regs']) < 3 or {r1op['regs'][1], r1op['regs'][2]} != {x, dest}:
                    fails.append('%s: sum_wave %x step1 %s' % (label, op['addr'], r1op['text']))
                    continue
                r1 = r1op['regs'][0]
                j = next_real(j)
                if j >= len(ops) or ops[j]['op'] != 'ds_swizzle_b32' or 'SWAP,8' not in ops[j]['text'] \
                   or len(ops[j]['regs']) < 2 or ops[j]['regs'][1] != r1:
                    fails.append('%s: sum_wave %x step2 missing %s' % (label, op['addr'], ops[j]['text'] if j < len(ops) else None))
                    continue
                sw1 = ops[j]['regs'][0]
                j = next_real(j)
                if j >= len(ops) or ops[j]['op'] != 'v_add_f32_e32' or len(ops[j]['regs']) < 3 or \
                   {ops[j]['regs'][1], ops[j]['regs'][2]} != {r1, sw1}:
                    fails.append('%s: sum_wave %x step3 %s' % (label, op['addr'], ops[j]['text'] if j < len(ops) else None))
                    continue
                r2 = ops[j]['regs'][0]
                j = next_real(j)
                if j >= len(ops) or ops[j]['op'] != 'ds_swizzle_b32' or 'SWAP,4' not in ops[j]['text'] \
                   or len(ops[j]['regs']) < 2 or ops[j]['regs'][1] != r2:
                    fails.append('%s: sum_wave %x step4 missing %s' % (label, op['addr'], ops[j]['text'] if j < len(ops) else None))
                    continue
                sw2 = ops[j]['regs'][0]
                j = next_real(j)
                if j >= len(ops) or ops[j]['op'] != 'v_add_f32_e32' or len(ops[j]['regs']) < 3 or \
                   {ops[j]['regs'][1], ops[j]['regs'][2]} != {r2, sw2}:
                    fails.append('%s: sum_wave %x step5 %s' % (label, op['addr'], ops[j]['text'] if j < len(ops) else None))
                    continue
                r3 = ops[j]['regs'][0]
                j = next_real(j)
                if j >= len(ops) or ops[j]['op'] != 'v_add_f32_dpp' or 'quad_perm:[2,3,0,1]' not in ops[j]['text'] \
                   or len(ops[j]['regs']) < 3 or ops[j]['regs'][1] != r3 or ops[j]['regs'][2] != r3:
                    fails.append('%s: sum_wave %x step6 %s' % (label, op['addr'], ops[j]['text'] if j < len(ops) else None))
                    continue
                r4 = ops[j]['regs'][0]
                j = next_real(j)
                if j >= len(ops) or ops[j]['op'] != 'v_add_f32_dpp' or 'quad_perm:[1,0,3,2]' not in ops[j]['text'] \
                   or len(ops[j]['regs']) < 3 or ops[j]['regs'][1] != r4 or ops[j]['regs'][2] != r4:
                    fails.append('%s: sum_wave %x step7 %s' % (label, op['addr'], ops[j]['text'] if j < len(ops) else None))
                    continue
                sw_sites.append((i, x))
            elif ops[j]['op'].startswith('v_max_f32'):
                # maximum<32>: xor16 max, xor8 max, xor4 max, dpp max2, dpp max1
                jj = j
                seq = []
                for _ in range(24):
                    if jj >= len(ops):
                        break
                    if ops[jj]['op'] not in skip:
                        seq.append(ops[jj])
                    jj += 1
                    if any(o['op'] == 'v_max_f32_dpp' and 'quad_perm:[1,0,3,2]' in o['text'] for o in seq):
                        break
                txt = ' | '.join(o['text'] for o in seq)
                if ('quad_perm:[2,3,0,1]' in txt and 'quad_perm:[1,0,3,2]' in txt and
                        'SWAP,8' in txt and 'SWAP,4' in txt and 'v_max_f32_dpp' in txt):
                    max_sites += 1
                else:
                    fails.append('%s: permlanex16 %x not sum_wave or maximum: %s' % (label, op['addr'], txt[:200]))
            else:
                fails.append('%s: permlanex16 %x followed by %s' % (label, op['addr'], ops[j]['text']))
        if len(sw_sites) != 64:
            fails.append('%s: expected 64 sum_wave<32> sites, found %d' % (label, len(sw_sites)))
        if max_sites != 1:
            fails.append('%s: expected 1 maximum<32> site, found %d' % (label, max_sites))
        inputs = {x for _, x in sw_sites}
        if inputs != site_accs:
            fails.append('%s: sum_wave inputs != job accumulators (%d vs %d)' % (label, len(inputs), len(site_accs)))
        return fails, {'sum_wave_sites': len(sw_sites), 'maximum_sites': max_sites}
    else:
        perms = [i for i, op in enumerate(ops) if op['op'].startswith('v_permlanex16')]
        if perms:
            fails.append('%s: unexpected permlanex16 in lanes=8 kernel' % label)
        sws = [i for i, op in enumerate(ops) if op['op'] == 'ds_swizzle_b32']
        sw_sites = []
        for i in sws:
            op = ops[i]
            if 'SWAP,4' not in op['text'] or len(op['regs']) < 2:
                fails.append('%s: swizzle %x unexpected %s' % (label, op['addr'], op['text']))
                continue
            x = op['regs'][1]
            sw = op['regs'][0]
            j = next_real(i)
            if j >= len(ops) or ops[j]['op'] != 'v_add_f32_e32' or len(ops[j]['regs']) < 3 or \
               {ops[j]['regs'][1], ops[j]['regs'][2]} != {x, sw}:
                fails.append('%s: sum_wave8 %x step1 %s' % (label, op['addr'], ops[j]['text'] if j < len(ops) else None))
                continue
            r1 = ops[j]['regs'][0]
            j = next_real(j)
            if j >= len(ops) or ops[j]['op'] != 'v_add_f32_dpp' or 'quad_perm:[2,3,0,1]' not in ops[j]['text'] \
               or len(ops[j]['regs']) < 3 or ops[j]['regs'][1] != r1 or ops[j]['regs'][2] != r1:
                fails.append('%s: sum_wave8 %x step2 %s' % (label, op['addr'], ops[j]['text'] if j < len(ops) else None))
                continue
            r2 = ops[j]['regs'][0]
            j = next_real(j)
            if j >= len(ops) or ops[j]['op'] != 'v_add_f32_dpp' or 'quad_perm:[1,0,3,2]' not in ops[j]['text'] \
               or len(ops[j]['regs']) < 3 or ops[j]['regs'][1] != r2 or ops[j]['regs'][2] != r2:
                fails.append('%s: sum_wave8 %x step3 %s' % (label, op['addr'], ops[j]['text'] if j < len(ops) else None))
                continue
            sw_sites.append((i, x))
        if len(sw_sites) != 64:
            fails.append('%s: expected 64 sum_wave<8> sites, found %d' % (label, len(sw_sites)))
        inputs = {x for _, x in sw_sites}
        if inputs != site_accs:
            fails.append('%s: sum_wave8 inputs != job accumulators (%d vs %d)' % (label, len(inputs), len(site_accs)))
        return fails, {'sum_wave_sites': len(sw_sites)}


def analyze_reduce(k, label):
    fails = []
    ops = k.ops
    backedges = [i for i, op in enumerate(ops)
                 if op['branch'] and not op['uncond'] and op['target'] is not None and op['target'] < op['addr']]
    if len(backedges) != 1:
        fails.append('%s: expected exactly 1 loop backedge, got %d' % (label, len(backedges)))
    topk_load = None
    for i, op in enumerate(ops):
        if op['op'] == 's_load_b32' and '0x60' in op['text']:
            topk_load = i
            break
    if topk_load is None:
        fails.append('%s: p.topk load (kernarg+0x60) missing' % label)
        return fails, {}
    topk_reg = ops[topk_load]['regs'][0]
    loop = None
    for i in backedges:
        op = ops[i]
        lo = k.addr_to_idx.get(op['target'])
        if lo is None:
            continue
        body = ops[lo:i]
        if any(o['op'] == 'v_and_b32_e32' and '7' in o['regs'] for o in body) and \
           any('global_load_u16' in o['op'] for o in body):
            loop = (lo, i)
            break
    if loop is None:
        fails.append('%s: topk reduce loop not found' % label)
        return fails, {}
    lo, hi = loop
    body = ops[lo:hi]
    if ops[hi]['op'] != 's_cbranch_scc0':
        fails.append('%s: loop branch is %s, expected s_cbranch_scc0' % (label, ops[hi]['op']))
    # order load before loop (schedule->order at offset 16)
    order_load = None
    for j in range(lo):
        if ops[j]['op'] == 'global_load_b32' and 'offset:16' in ops[j]['text']:
            order_load = j
    if order_load is None:
        fails.append('%s: schedule->order load (offset 16) missing before loop' % label)
        order_reg = None
    else:
        order_reg = ops[order_load]['regs'][0]
    # order slot extract and shift
    ands = [j for j in body if j['op'] == 'v_and_b32_e32']
    shifts = [j for j in body if j['op'] == 'v_lshrrev_b32_e32']
    if order_reg is None or not any(o['regs'][1] == '7' and o['regs'][2] == order_reg for o in ands):
        fails.append('%s: order&7 on order register missing in reduce loop' % label)
    if order_reg is None or not any(o['regs'][0] == order_reg and o['regs'][2] == order_reg and '3' in o['regs'][1:]
                                    for o in shifts):
        fails.append('%s: order>>=3 in place missing in reduce loop' % label)
    if not any(o['op'] == 'global_load_u16' for o in body):
        fails.append('%s: partial bf16 load missing in reduce loop' % label)
    if not any(o['op'] == 'v_lshlrev_b32_e32' and '16' in o['regs'] for o in body):
        fails.append('%s: bf16 expand <<16 missing in reduce loop' % label)
    adds = [j for j in range(lo, hi) if ops[j]['op'] == 'v_add_f32_e32']
    if len(adds) != 1:
        fails.append('%s: expected 1 loop f32 add, got %d' % (label, len(adds)))
    else:
        aop = ops[adds[0]]
        if len(aop['regs']) < 3 or aop['regs'][1] != aop['regs'][0]:
            fails.append('%s: loop accumulator not in-place add: %s' % (label, aop['text']))
    # loop trip count: s_add_i32 topk, topk, -1 ; s_cmp_eq topk, 0 ; s_cbranch_scc0
    dec_ok = False
    cmp_ok = False
    for j in range(lo, hi):
        o = ops[j]
        if o['op'] == 's_add_i32' and len(o['regs']) >= 3 and o['regs'][0] == topk_reg and \
           o['regs'][1] == topk_reg and o['regs'][2] == '-1':
            dec_ok = True
        if o['op'] == 's_cmp_eq_u32' and len(o['regs']) >= 2 and o['regs'][0] == topk_reg and \
           o['regs'][1] == '0':
            cmp_ok = True
    if not (dec_ok and cmp_ok):
        fails.append('%s: loop trip count (p.topk decrement/cmp) missing' % label)
    # sum init to 0 before loop
    sumreg = ops[adds[0]]['regs'][0] if adds else None
    if sumreg is not None:
        init = None
        for j in range(lo):
            if sumreg in k.defs[j]:
                init = j
        if init is None or ops[init]['op'] != 'v_mov_b32_e32' or len(ops[init]['regs']) < 2 or \
           ops[init]['regs'][1] != '0':
            fails.append('%s: accumulator %s not zero-initialised before loop' % (label, sumreg))
    # routed index: base = r*topk + m (mad using topk), add slot, * k + col (mad using k)
    pre_mads = [j for j in range(lo) if ops[j]['op'] == 'v_mad_u64_u32' and topk_reg in ops[j]['regs']]
    if not pre_mads:
        fails.append('%s: r*topk base mad missing before loop' % label)
    # k loaded at kernarg+0x50+4 (s5 in s[4:5] b64 load at 0x50)
    k_load = None
    for j in range(lo):
        if ops[j]['op'] == 's_load_b64' and '0x50' in ops[j]['text'] and len(ops[j]['regs']) >= 2:
            k_load = ops[j]['regs'][1]
    if k_load is None:
        fails.append('%s: m/k kernarg load at 0x50 missing' % label)
    else:
        body_mads = [j for j in range(lo, hi)
                     if ops[j]['op'] == 'v_mad_u64_u32' and k_load in ops[j]['regs']]
        if not body_mads:
            fails.append('%s: (base+slot)*k+col mad missing in loop' % label)
    if not any(o['op'] == 'v_add_nc_u32_e32' for o in body):
        fails.append('%s: slot add missing in loop' % label)
    # post-loop: shared bf16 load at partial + 2*i, expand, add shared last, store fp32
    after_adds = [j for j in range(hi + 1, len(ops)) if ops[j]['op'] == 'v_add_f32_e32']
    if len(after_adds) != 1:
        fails.append('%s: expected 1 post-loop f32 add, got %d' % (label, len(after_adds)))
    else:
        aop = ops[after_adds[0]]
        if len(aop['regs']) < 3 or sumreg not in (aop['regs'][1], aop['regs'][2]):
            fails.append('%s: post-loop add does not combine routed sum: %s' % (label, aop['text']))
    post_loads = [j for j in range(hi + 1, len(ops)) if ops[j]['op'] == 'global_load_u16']
    if len(post_loads) != 1:
        fails.append('%s: expected 1 post-loop shared bf16 load, got %d' % (label, len(post_loads)))
    else:
        pl = post_loads[0]
        if not any(j > pl and ops[j]['op'] == 'v_lshlrev_b32_e32' and '16' in ops[j]['regs']
                   for j in range(pl + 1, len(ops))):
            fails.append('%s: shared bf16 expand missing' % label)
        if after_adds and after_adds[0] < pl:
            fails.append('%s: shared add before shared load' % label)
        # 2*i byte offset: v_lshlrev_b64 with shift 1 between loop and shared load
        if not any(ops[j]['op'] == 'v_lshlrev_b64' and '1' in ops[j]['regs'][1:]
                   for j in range(hi + 1, pl)):
            fails.append('%s: shared index shift by 1 missing' % label)
    stores = [j for j in range(hi + 1, len(ops)) if ops[j]['op'] == 'global_store_b32']
    if len(stores) != 1:
        fails.append('%s: expected 1 fp32 store, got %d' % (label, len(stores)))
    total_f32_adds = [j for j, o in enumerate(ops) if o['op'] == 'v_add_f32_e32']
    if len(total_f32_adds) != 2:
        fails.append('%s: expected exactly 2 f32 adds in kernel, got %d' % (label, len(total_f32_adds)))
    return fails, {'loop': (hex(ops[lo]['addr']), hex(ops[hi]['addr'])), 'loop_add': len(adds),
                   'post_add': len(after_adds), 'stores': len(stores),
                   'topk_reg': topk_reg, 'order_reg': order_reg, 'k_reg': k_load}


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'final.dis'
    funcs = parse_dis(path)
    all_fails = []
    print('== HALO-28 wide-dedup ISA dataflow audit ==')
    print('disassembly:', path, 'functions:', len(funcs))
    fp64 = []
    for f in funcs:
        for op in f['ops']:
            if re.search(r'\b(v_|s_|ds_|global_|flat_)?(f64|d64)', op['op']):
                fp64.append((f['name'], hex(op['addr']), op['text']))
    if fp64:
        all_fails.append('FP64 instructions found: %s' % fp64[:5])
    else:
        print('FP64 instructions: 0')
    project_count = 0
    for f in funcs:
        name = f['name']
        if 'dedup_wide_project' not in name:
            continue
        project_count += 1
        k = Kernel(f)
        short = name.replace('_ZN6halo2818dedup_wide_project', 'project')
        if 'ILb1E' in name:
            lanes = 32
        else:
            lanes = 8
        fails, info = analyze_project(k, short)
        swf, swinfo = analyze_sum_wave(k, short, lanes, info.get('site_accs', set()))
        fails += swf
        info.update(swinfo)
        status = 'PASS' if not fails else 'FAIL'
        print('\n[%s] %s (lanes=%d, ops=%d)' % (status, short, lanes, len(k.ops)))
        print('  sites=%s fmac=%s weight_regs=%s weight_defs=%s def_opcodes=%s def_blocks=%s' %
              (info.get('sites'), info.get('fmac_ops'), info.get('weight_regs'),
               info.get('weight_defs'), info.get('weight_def_opcodes'), info.get('weight_def_blocks')))
        print('  groups=%s loop=%s loop_loads=%s' %
              (info.get('groups'), info.get('loop'), info.get('loop_loads')))
        print('  wscale_def=%s sum_wave=%s maximum=%s' %
              (info.get('wsc_def'), info.get('sum_wave_sites'), info.get('maximum_sites')))
        for x in fails:
            print('  FAIL:', x)
        all_fails += fails
    if project_count != 6:
        all_fails.append('expected 6 project kernels (First/W2 x raw/U2 routed + shared), found %d' % project_count)
    for f in funcs:
        if 'dedup_wide_reduce' in f['name']:
            k = Kernel(f)
            fails, info = analyze_reduce(k, 'reduce')
            print('\n[%s] reduce ops=%d info=%s' % ('PASS' if not fails else 'FAIL', len(k.ops), info))
            for x in fails:
                print('  FAIL:', x)
            all_fails += fails
    print('\n== RESULT:', 'PASS' if not all_fails else 'FAIL (%d)' % len(all_fails), '==')
    sys.exit(1 if all_fails else 0)


if __name__ == '__main__':
    main()
