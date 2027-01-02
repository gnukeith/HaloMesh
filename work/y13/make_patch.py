import pathlib, re
src = pathlib.Path('/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels/runtime/src/dspine2.cpp').read_text()
cand = pathlib.Path('candidate4_unordered_fast.inc').read_text()
cand = cand.replace('static bool dspine2_merge_topk_unordered_fast4(',
                    'static bool dspine2_merge_topk_unordered_fast(')
assert 'dspine2_merge_topk_unordered_fast4' not in cand
anchor = 'void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,'
assert src.count(anchor) == 1, src.count(anchor)
out = src.replace(anchor, cand + '\n' + anchor)
body = '''    if (!ordered && k_out > 64u &&
        dspine2_merge_topk_unordered_fast(rank_ids, rank_vals, rows, k_per_rank, k_out, out_ids,
                                          out_vals))
        return;
'''
sig = '''                        bool ordered) {
'''
assert out.count(sig) == 1, out.count(sig)
out = out.replace(sig, sig + body)
pathlib.Path('patch/dspine2.cpp.new').write_text(out)
print('patched file written, bytes', len(out))