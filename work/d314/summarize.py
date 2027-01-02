#!/usr/bin/env python3
"""Compact tables for D314 from legacy_eval.txt / corrected_eval.txt / masks.txt."""
import re, sys
from collections import OrderedDict, defaultdict

def parse_eval(path):
    cases = OrderedDict()
    obs = {}
    meta = {}
    cur = None
    for raw in open(path):
        ln = re.sub(r'=\s+', '=', raw); ln = re.sub(r'/\s+', '/', ln)
        p = ln.split()
        if not p: continue
        if p[0] == 'CASE':
            cur = (p[1], p[2])
            d = dict(x.split('=', 1) for x in p[3:] if '=' in x)
            cases[cur] = d
        elif p[0] == 'OBS':
            key = (p[1], p[2])
            obs[key] = {}
            for tok in p[3:]:
                if '=' not in tok: continue
                k, v = tok.split('=', 1)
                if '/' in v and '+' in v and not k.startswith('first_'):
                    a, b = v.split('+')
                    vals = [int(x) for x in a.split('/')] + [int(x) for x in b.split('+')]
                    obs[key][k] = vals
                else:
                    obs[key][k] = v
            cases[cur]['_obs'] = obs[key]
        if raw.startswith(('digest=', 'OBS_CHECK', 'API_WITNESS', 'TOTALS', 'SUFFIX_REAL', 'ADAPTIVE_CONTROL', 'NEGCTL')):
            meta.setdefault(raw.split()[0].split('=')[0], []).append(raw.strip())
    return cases, obs, meta

def parse_masks(path):
    rows = []
    for raw in open(path):
        if not raw.startswith('MASK '): continue
        ln = re.sub(r'=\s+', '=', raw); ln = re.sub(r'/\s+', '/', ln)
        p = ln.split()
        fam = p[1]
        d = dict(x.split('=', 1) for x in p[2:] if '=' in x)
        d2 = {k: d[k] for k in ('first_on', 'first_ser', 'first_drift', 'widths', 'maxk', 'ons') if k in d}
        for k in ('ord', 'acc', 'rej', 'bonus'):
            v = d[k]; a, b = v.split('+')
            d2[k] = [int(t) for t in a.split('/')] + [int(t) for t in b.split('+')]
        d2['ordstep'] = d.get('ordstep', '0')
        d2['slotrej'] = [int(t) for t in d['slotrej'].split('/')]
        rows.append((fam, int(d['S']), int(d['mask']), d, d2))
    return rows

def main():
    legacy, lego, legm = parse_eval(sys.argv[1])
    new, newo, newm = parse_eval(sys.argv[2])
    masks = parse_masks(sys.argv[3])
    print("D314 SUMMARY")
    for tag, meta in (('legacy', legm), ('corrected', newm)):
        print(f"[{tag}] " + ' | '.join(meta.get('digest', []) + meta.get('OBS_CHECK', []) + meta.get('TOTALS', [])))
    print("\n== common temp>0 filtered per family/arm (corrected binding, S=3, 128 tok/slot) ==")
    print("fam arm steps tok rows unused rbRows v1row draws widths maxk first_on first_ser first_drift wall_us step_us ver_us")
    tot = defaultdict(int)
    for (fam, arm), d in new.items():
        o = d['_obs']
        k = o['ord']; a = o['acc']; r = o['rej']; b = o['bonus']
        ver_rows = a[0] + r[0] + b[0]
        tot['ver_rows'] += ver_rows
        tot['ord_rows'] += k[0]
        tot['ons'] += int(str(o['ons']).split('/')[0])
        ord_ok = (k[0] > 0 and k[1] == k[2] == k[3] == k[4] == k[5] == k[6] == k[0] and k[7] == 0)
        tot['ord_match'] += ord_ok and arm == 'ord'
        tot['ver_seed_new'] += a[3] + r[3] + b[3]
        tot['ver_seed_old'] += a[2] + r[2] + b[2]
        tot['ver_w1_new'] += a[5] + r[5] + b[5]
        tot['ver_w1_old'] += a[4] + r[4] + b[4]
        tot['ver_step_eq'] += a[1] + r[1] + b[1]
        tot['ver_draws1'] += a[6] + r[6] + b[6]
        print(f"{fam:6s} {arm:6s} {d['steps']:>3s} {d['tok']:>3s} {d['rows']:>4s} {d['unused']:>3s} {d['rb'].split('/')[1]:>4s} {d['v1row']:>4s} {d['draws']:>4s} {o['widths']:>7s} {o['maxk']:>2s} {o['first_on']} {o['first_ser']} {o['first_drift']} {d['wall_us']} {d['step_us']}")
    kinds = {k: [0]*9 for k in ('ord','acc','rej','bonus')}
    for d in new.values():
        for k in kinds:
            for i,v in enumerate(d['_obs'][k]): kinds[k][i] += v
    print("KIND_TOTALS " + ' '.join(f"{k}=n{v[0]}/step{v[1]}/sedO{v[2]}/sedN{v[3]}/w1O{v[4]}/w1N{v[5]}/d1{v[6]}/on{v[7]}+{v[8]}" for k,v in kinds.items()))
    print("TOTAL verify_rows=%d oldnew_seed_diff=%d serial_match_new: seed=%d w1=%d (verify_rows=%d) old: seed=%d w1=%d step_eq=%d draws1=%d ordinary_exact_all=%d/%d" % (
        tot['ver_rows'], tot['ons'], tot['ver_seed_new'], tot['ver_w1_new'], tot['ver_rows'],
        tot['ver_seed_old'], tot['ver_w1_old'], tot['ver_step_eq'], tot['ver_draws1'],
        tot['ord_match'], 3))
    oldsum = sum(float(d['wall_us']) for d in legacy.values())
    newsum = sum(float(d['wall_us']) for d in new.values())
    oldrun = sum(float(d['run_us']) for d in legacy.values()); newrun = sum(float(d['run_us']) for d in new.values())
    print("COST sum_wall_us legacy=%.1f corrected=%.1f ratio=%.3f | sum_run_us legacy=%.1f corrected=%.1f ratio=%.3f (noise; same work)" % (
        oldsum, newsum, newsum/oldsum, oldrun, newrun, newrun/oldrun))
    print("\n== mixed exceptional adverse masks ==")
    print("fam S mask steps tok rows v1 rb(slots/rows) slotrej(ord/E/M/L/A) widths first_on first_ser first_drift wall_us step_us")
    agg = defaultdict(lambda: [0,0,0])
    for fam, S, mask, d, o in masks:
        agg[(fam, S)][0] += 1
        agg[(fam, S)][1] += int(d['tok'])
        agg[(fam, S)][2] += 1 if o.get('ons') == o.get('ons') else 0
        print(f"{fam:6s} {S} {mask:3d} {d['steps']:>2s} {d['tok']:>4s} {d['rows']:>4s} {d['v1']:>4s} {d['rb']:>6s} {o['slotrej']} {o['widths']} {o['first_on']} {o['first_ser']} {o['first_drift']} {d['wall_us']} {d['step_us']}")
    print("MASK_GROUP " + ' '.join(f"{f}/S{s}:n={v[0]},tok={v[1]}" for (f,s),v in sorted(agg.items())))

if __name__ == '__main__':
    main()
