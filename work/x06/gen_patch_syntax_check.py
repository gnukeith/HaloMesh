import pathlib
D = r"/workspace/HaloMesh/work/x06/v8patch"
X = r"/workspace/HaloMesh/work/x06"
src = pathlib.Path(D + "/b/runtime/src/forward.cpp").read_text().splitlines()
start = next(i for i, l in enumerate(src) if "A81 shadow. Reads only values" in l)
while not src[start].startswith("#if HM_A81_SHADOW"):
    start -= 1
end = next(i for i in range(start, len(src)) if src[i].strip() == "#endif")
block = "\n".join(src[start:end + 1])
tpl = pathlib.Path(X + "/patch_syntax_check.tmpl").read_text()
pathlib.Path(X + "/patch_syntax_check.cpp").write_text(tpl.replace("/*@@BLOCK@@*/", block))
print("extracted", block.count(chr(10)) + 1, "lines")
