#!/usr/bin/env python3
"""What a published safetensors header can and cannot say.

Reads header-only captures, never a payload byte, and reports the exact cost
of the census that would be needed to decide whether an E8M0 scale byte of 255
occurs in the published checkpoint.

  header_probe.py <dir-with-*-header.bin>
"""
import glob
import json
import os
import struct
import sys


def main():
    d = sys.argv[1]
    files = sorted(glob.glob(os.path.join(d, "*-header.bin")))
    if not files:
        print("no header captures under %s" % d)
        return 2
    total_tensors = 0
    scale_tensors = 0
    scale_bytes = 0
    payload_bytes = 0
    header_bytes = 0
    per_file = []
    for path in files:
        size = os.path.getsize(path)
        with open(path, "rb") as fh:
            blob = fh.read()
        hlen = struct.unpack_from("<Q", blob, 0)[0]
        head = json.loads(blob[8:8 + hlen].decode("utf-8"))
        body = size - 8 - hlen
        payload_bytes += body
        header_bytes += 8 + hlen
        n = 0
        for name, info in head.items():
            if name == "__metadata__":
                continue
            n += 1
            if name.endswith("weight_scale"):
                lo, hi = info["data_offsets"]
                scale_tensors += 1
                scale_bytes += hi - lo
        total_tensors += n
        per_file.append((os.path.basename(path), n, body))

    print("header captures            %d" % len(files))
    print("declared tensors           %d" % total_tensors)
    print("header bytes read          %d" % header_bytes)
    print("payload bytes present      %d" % payload_bytes)
    print("E8M0 scale tensors         %d" % scale_tensors)
    print("E8M0 scale bytes declared  %d (%.1f MiB)" % (scale_bytes, scale_bytes / 1048576.0))
    print("")
    print("per capture (name, tensors, payload bytes):")
    for name, n, body in per_file:
        print("  %-34s %6d %12d" % (name, n, body))
    print("")
    if payload_bytes == 0:
        print("VERDICT: these captures carry no payload byte at all, so no value")
        print("frequency of any kind - including the E8M0 255 frequency - can be")
        print("derived from them.  A header gives dtype, shape and byte offsets.")
        print("Deciding reachability would require reading the %d declared scale" % scale_bytes)
        print("bytes above from the real checkpoint, which this lane may not do.")
    else:
        print("VERDICT: %d payload bytes are present; a census is possible here," % payload_bytes)
        print("but only over the tensors these captures actually carry.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
