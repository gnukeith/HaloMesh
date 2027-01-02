import pathlib, sys
src = pathlib.Path(sys.argv[1]).read_text()
start = src.index("static void engram_operand_slot")
end = src.index("\n}\n", start) + 3
pathlib.Path(sys.argv[2]).write_text(src[start:end])
print("extracted", end - start, "bytes")
