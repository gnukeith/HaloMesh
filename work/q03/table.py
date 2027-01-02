from pathlib import Path

def args_of(sym):
    tag = "grouped_project<"
    i = sym.find(tag)
    if i < 0:
        return None
    j = i + len(tag)
    depth = 1
    while j < len(sym) and depth:
        if sym[j] == "<":
            depth += 1
        elif sym[j] == ">":
            depth -= 1
            if depth == 0:
                break
        j += 1
    return sym[i + len(tag):j].replace(" ", "")

def load(p):
    out = {}
    for line in Path(p).read_text().splitlines()[1:]:
        parts = line.split(",", 5)
        if len(parts) < 6:
            continue
        k = args_of(parts[5])
        if k is None:
            continue
        out[k] = (int(parts[0]), int(parts[3]), int(parts[4]))
    return out

base = load("/tmp/hm-delivery-study.CoKUaGGX/review/cycle/q02/base.csv")
pair = load("/tmp/hm-delivery-study.CoKUaGGX/review/cycle/q02/paired.csv")
LDS = 131072
print("variant,scratch_B,vgpr_paired,vgpr_base,LDS_base,LDS_paired,groups_base,groups_paired,pred_vgpr_after")
rows = 0
for k in sorted(pair):
    if ",2u," not in k:
        continue
    s, v, l = pair[k]
    b = base.get(k.replace(",2u,", ","))
    if not b:
        print(k, "NO BASE MATCH")
        continue
    rows += 1
    print(f"{k},{s},{v},{b[1]},{b[2]},{l},{LDS // b[2]},{LDS // l},{v + s // 4}")
print("rows", rows, "base variants", len(base), "paired variants", len(pair))
