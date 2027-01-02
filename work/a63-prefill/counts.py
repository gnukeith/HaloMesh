"""Logical operations for successful solo text prefill. No timing or DRAM estimates."""
from collections import Counter
from study import K, N, ceildiv

ARENA = 128 << 20
WIRE = 10 << 20


def chunks(count, cap):
    step = ceildiv(count, ceildiv(count, cap))
    return [min(step, count-i) for i in range(0, count, step)]


def live(start, stop, ends):
    # YocoPlan::begin and full spans only, union across compact reads.
    return ends is None or any(max(start, end//128*128-(40-layer)*128) < min(stop, end)
                               for end in ends for layer in (24, 28, 32, 36))


def owners(m):
    return [m//3+(r < m%3) for r in range(3)]


def frames(m, blocks):
    stride = 4*(1+K+2048*blocks)
    cap = WIRE//stride//3
    loads = owners(m)
    rounds = ceildiv(max(loads), cap)
    # Three pre-exchange sticky-status syncs, one per nonempty D2H and
    # three after peer H2D before each nonfinal staging-buffer reuse.
    syncs = 3*rounds
    size = 0
    for off in range(0, max(loads), cap):
        rows = [max(0, min(cap, n-off)) for n in loads]
        payload = sum(stride*r if r else 4 for r in rows)
        assert payload <= WIRE
        size += payload
        syncs += sum(r > 0 for r in rows)
    return rounds, size, syncs


def check_boundaries():
    assert owners(47) == [16, 16, 15]
    assert frames(1023, True) == (1, 1023*10244, 6)
    assert frames(1024, True) == (2, 1024*10244+8, 10)
    assert frames(4096, False) == (1, 4096*2052, 6)
    edge = N//128*128-16*128
    assert not live(0, edge, (N,)) and live(edge, edge+1, (N,))
    assert live(0, edge, (2048, N)) and live(0, edge, None)
    for ends in ((N,), (8192, 8300, 16384, N), (131072, 131073, N)):
        for layer in (24, 28, 32, 36):
            for end in ends:
                for pos in range(max(0, end//128*128-(40-layer)*128), end):
                    assert live(pos, pos+1, ends)
    assert chunks(96, 81) == [48, 48]


def simulate(step, ends, distributed=True):
    c = Counter()
    # Aligned 8192 steps split on the 4096 grid, 4096 steps halve under ping-pong.
    assert step in (8192, 4096)
    for p in range(0, N, step):
        m = min(N-p, step)
        cut = (m+128)//256*128 if m >= 256 else m
        for start, stop in ((p, p+cut), (p+cut, p+m)):
            if stop == start:
                continue
            for layer in (2, 8, 14, 20):
                cr = 1 if layer == 20 else 2
                n, rows = stop//cr, stop-start
                blocks = ceildiv(n, 8)
                stride = ceildiv(n*cr, 128)
                words = 2+max(ceildiv(n, 1024)*256, blocks+ceildiv(blocks, 1024)*256)
                old_cap = min(4096, 64*8192//stride, ARENA//(4*n), (36 << 20)//(4*words))
                new_cap = min(4096, ARENA//(4*max(blocks, 8*K)))
                assert n > K and new_cap*K*4 <= 36 << 20
                dist = distributed and n >= 32768 and rows >= 4
                loads = owners(rows) if dist else [rows]*3
                old = [m for load in loads for m in chunks(load, old_cap)]
                # All simulated dense chunks take the combined or 513 one-launch path.
                assert min(old) >= 2 and max(old)*blocks*5 <= 32 << 20
                c['dense_calls'] += 1
                c['distributed_calls'] += dist
                c['old_launch'] += 3*len(old)
                c['old_scores'] += n*sum(loads)
                c['peak_words'] += blocks*sum(loads)
                c['useful_scores'] += (1 if dist else 3)*sum(i//cr for i in range(start+1, stop+1))
                dead = layer == 20 and not live(start, stop, ends)
                if dist:
                    for label, send in [('old', layer == 20), ('short', layer == 20 and not dead)]:
                        rounds, size, syncs = frames(rows, send)
                        c[label+'_rounds'] += rounds
                        c[label+'_bytes'] += size
                        c[label+'_syncs'] += syncs
                    if layer == 20:
                        c['L20_dist_rows'] += rows
                        c['dead_dist_rows'] += rows*dead
                if n < 65536 or min(old) < 9 or (layer == 20 and not dead):
                    continue
                new = [m for load in loads for m in chunks(load, new_cap)]
                assert min(new) >= 9 and min(start//cr, n) >= 8*K
                label = 'ext' if layer == 20 else 'half'
                c[label+'_rows'] += sum(loads)
                c[label+'_before'] += 3*len(old)
                c[label+'_after'] += 4*len(new)
                c[label+'_dense'] += n*sum(loads)
                c[label+'_replay'] += 8*K*sum(loads)
                c[label+'_tables'] += stride*sum(loads)
                c[label+'_masks'] += blocks*sum(loads)*(layer != 20)
    for labels in [('half',), ('half', 'ext')]:
        def total(key):
            return sum(c[label+'_'+key] for label in labels)
        c[labels[-1]+'_launch_target'] = total('before') >= 4*total('after')
        assert total('dense') > 10*total('replay')
        tag = labels[-1]
        c[tag+'_all_launch'] = c['old_launch']-total('before')+total('after')
        c[tag+'_all_scores'] = c['old_scores']-total('dense')+total('replay')
        c[tag+'_score_bytes_saved'] = 4*(total('dense')-total('replay'))
        c[tag+'_extra_products'] = 4096*total('replay')
        c[tag+'_extra_operand_bytes'] = 68*total('replay')+64*32*(68+4)*total('rows')
    return c


if __name__ == "__main__":
    assert __debug__, "run with checks enabled"
    check_boundaries()
    for config in [(8192, (N,)), (8192, None), (4096, (N,)), (8192, (N,), False),
                   (8192, (131072, 262144, 393216, 409600, N))]:
        result = simulate(*config)
        print(config, dict(result))
        if config[0] == 4096:
            assert (result['half_before'], result['half_after']) == (12033, 4968)
            assert not result['half_launch_target'] and not result['ext_launch_target']
            print("REJECT fragmented replay, failed 4x launch gate")
        else:
            assert result['half_launch_target'] and result['ext_launch_target']
