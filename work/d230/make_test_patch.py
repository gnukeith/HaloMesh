import difflib, hashlib
from pathlib import Path
PIN=Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y20/candidate")
t=(PIN/"runtime/tests/test_runtime.cpp").read_text()
inc=Path("delta_test_func.inc").read_text()
anchor="static void test_dspine2_early_stop_and_resolve_compact() {"
assert t.count(anchor)==1
t2=t.replace(anchor, inc+"\n"+anchor,1)
call="    test_dspine2_merge_unordered_sequence();\n"
assert t2.count(call)==1
t2=t2.replace(call, call+"    test_dspine2_y20_skip_depth();\n",1)
Path("cand_test_runtime.cpp").write_text(t2)
def diff(name,a,b):
    return "".join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),fromfile=f"a/{name}",tofile=f"b/{name}",n=3))
testdiff=diff("runtime/tests/test_runtime.cpp",t,t2)
Path("y20-skip-tests.diff").write_text(testdiff)
Path("y20-skip-full.diff").write_text(Path("y20-skip.diff").read_text()+testdiff)
print("test_runtime",hashlib.sha256(t2.encode()).hexdigest(),"testdiff",len(testdiff),"full",len(Path("y20-skip-full.diff").read_text()))
