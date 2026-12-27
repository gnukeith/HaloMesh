#include "../hip/codec_probe.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

using std::vector;

static void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

using Pair = std::array<uint8_t, 2>;

struct Scales {
    Pair lut;
    vector<uint32_t> bits, patches;
};

static Pair top_two(std::span<const uint8_t> raw) {
    unsigned count[256]{};
    for (auto b : raw) ++count[b];
    Pair lut{0, 1};
    if (count[1] > count[0]) std::swap(lut[0], lut[1]);
    for (unsigned i = 2; i < 256; ++i) {
        if (count[i] > count[lut[1]]) {
            lut[1] = i;
            if (count[i] > count[lut[0]]) std::swap(lut[0], lut[1]);
        }
    }
    return lut;
}

static Scales encode_scales(std::span<const uint8_t> raw, Pair lut) {
    check(raw.size() <= (1u << 24), "scale index exceeds 24 bits");
    Scales s{lut, vector<uint32_t>((raw.size() + 31) / 32), {}};
    for (uint32_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == lut[1]) s.bits[i / 32] |= 1u << (i % 32);
        else if (raw[i] != lut[0]) s.patches.push_back((i << 8) | raw[i]);
    }
    return s;
}

static void decode_scales(const Scales &s, std::span<uint8_t> out) {
    check(s.bits.size() == (out.size() + 31) / 32, "wrong scale word count");
    for (size_t i = 0; i < out.size(); ++i)
        out[i] = s.lut[(s.bits[i / 32] >> (i % 32)) & 1];
    for (uint32_t patch : s.patches) {
        check((patch >> 8) < out.size(), "invalid patch");
        out[patch >> 8] = patch & 255;
    }
}

static Scales roundtrip(std::span<const uint8_t> raw, Pair lut) {
    auto s = encode_scales(raw, lut);
    vector<uint8_t> out(raw.size());
    decode_scales(s, out);
    check(raw.empty() || !std::memcmp(raw.data(), out.data(), raw.size()), "scale mismatch");
    return s;
}

static size_t bf16(std::span<const uint16_t> raw) {
    using namespace hm::probe;
    auto exp = encode(raw, true);
    auto sm = encode(raw, false);
    auto view = [](const Field &f) {
        return View{f.lut.data(), f.offsets.data(), f.stream.data()};
    };
    vector<uint16_t> out(raw.size());
    for (unsigned i = 0; i < (raw.size() + tile - 1) / tile * lanes; ++i)
        decode_lane(view(exp), view(sm), out.data(), raw.size(), i);
    check(!std::memcmp(raw.data(), out.data(), raw.size_bytes()), "BF16 mismatch");
    return exp.bytes() + sm.bytes();
}

static void tests() {
    // Includes all NaN payloads, both zeros, infinities and subnormals.
    vector<uint16_t> words(65536);
    std::iota(words.begin(), words.end(), 0);
    bf16(words);
    try {
        bf16({});
        check(false, "empty BF16 input accepted");
    } catch (const std::invalid_argument &) {
        // No symbols to build a codebook.
    }
    for (unsigned n : {1, 31, 32, 33, 127, 128, 129, 8191})
        bf16(std::span(words).first(n));
    words.assign(hm::probe::tile + 1, 0x8000);
    bf16(words);
    // Fibonacci frequencies force the code length limit on rare symbols.
    unsigned a = 1, b = 1;
    for (unsigned i = 0; i < 20; ++i) {
        words.insert(words.end(), a, i * 129);
        unsigned next = a + b;
        a = b;
        b = next;
    }
    bf16(words);
    vector<uint8_t> bytes(256);
    std::iota(bytes.begin(), bytes.end(), 0);
    check(top_two(bytes) == Pair{0, 1}, "unstable top two");
    check(roundtrip(bytes, top_two(bytes)).patches.size() == 254, "scale escapes");
    check(roundtrip({}, {0, 1}).patches.empty(), "empty scales");
    bytes.assign(1031, 255);
    check(roundtrip(bytes, {0, 1}).patches.size() == bytes.size(), "full escape table");
    bytes[31] = bytes[32] = bytes.back() = 128;
    check(top_two(bytes) == Pair{255, 128}, "wrong top two");
    check(roundtrip(bytes, top_two(bytes)).patches.empty(), "spurious escape");
}

struct Totals {
    size_t count{}, raw{}, old{}, packed{};

    void add(unsigned bytes, unsigned stored, size_t compressed) {
        ++count;
        raw += bytes;
        old += stored;
        packed += compressed;
    }

    void print(const char *name) const {
        check(count != 0, "no tensors");
        std::printf("%s n=%zu raw=%zu old=%zu new=%zu ratio=%.6f saving=%.4f%%\n",
                    name, count, raw, old, packed, double(packed) / raw,
                    100.0 * (1 - double(packed) / old));
    }
};

/* Reproduce a rank census from the repository root with the existing sharder.
Set ROOT, RANK and KIND (scales or bf16), then pipe this Python reader into the probe.
Use pipefail so a failed digest or incomplete shard fails the run.

python3 -B - "$ROOT" "$RANK" "$KIND" <<'PYTHON' | ./probe "$KIND"
import hashlib, json, pathlib, struct, sys
from ops.shard_model import unpack_ue8m0_2bit, unpack_zipserv3b_bf16
root, rank, kind = pathlib.Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
ts = json.loads((root / f"rank{rank}.manifest.json").read_bytes())["tensors"]
names = ("wq_a", "wq_b", "wkv", "wo_b")
seen = set()
for section in ("text", "mtp"):
    with (root / f"rank{rank}.{section}.bin").open("rb") as f:
        for t in ts:
            n, d = t["name"], t["destination"]
            if d["section"] != section: continue
            if kind == "scales" and ".ffn.experts." in n and n.endswith(".scale"):
                unpack = unpack_ue8m0_2bit
            elif kind == "bf16" and n.startswith("layers.") and n.endswith(tuple(f".attn.{w}.weight" for w in names)):
                unpack = unpack_zipserv3b_bf16
            else: continue
            f.seek(int(d["offset"]))
            b = f.read(int(d["stored_length"]))
            raw = unpack(b)
            if n in seen or hashlib.sha256(raw).hexdigest() != d["sha256"]: raise ValueError(n)
            seen.add(n)
            if kind == "scales":
                tag = 2 * (section == "mtp") + (int.from_bytes(b[32:40], "little") != 0)
            else:
                tag = names.index(n.split(".")[-2])
            sys.stdout.buffer.write(struct.pack("<III", len(raw), len(b), tag))
            sys.stdout.buffer.write(raw)
PYTHON
*/

// Stream one rank at a time. Each record has three little-endian uint32s
// (raw bytes, stored bytes, tag) followed by verified unpacked tensor bytes.
static void census(bool scales) {
    Totals groups[4];
    const char *names[] = {"wq_a", "wq_b", "wkv", "wo_b"};
    Totals total;
    size_t old_clean = 0, clean = 0, patches = 0;
    for (;;) {
        uint32_t h[3];
        size_t got = std::fread(h, 1, sizeof(h), stdin);
        if (!got) break;
        check(got == sizeof(h), "short header");
        auto [bytes, stored, tag] = h;
        check(bytes && stored, "empty tensor");
        if (!scales) {
            check(bytes <= (1u << 27) && !(bytes % 2) && tag < 4, "invalid BF16 header");
            vector<uint16_t> raw(bytes / 2);
            check(std::fread(raw.data(), 1, bytes, stdin) == bytes, "short tensor");
            size_t packed = bf16(raw);
            groups[tag].add(bytes, stored, packed);
            total.add(bytes, stored, packed);
            continue;
        }
        check(bytes <= (1u << 24) && tag < 4, "invalid scale header");
        vector<uint8_t> raw(bytes);
        check(std::fread(raw.data(), 1, bytes, stdin) == bytes, "short tensor");
        auto s = roundtrip(raw, top_two(raw));
        old_clean += (tag & 1) == 0;
        clean += s.patches.empty();
        patches += s.patches.size();
        // Two LUT bytes, one bit per scale (word padded), 24-bit index + byte per patch.
        size_t packed = 2 + 4 * (s.bits.size() + s.patches.size());
        groups[tag >> 1].add(bytes, stored, packed);
        total.add(bytes, stored, packed);
    }
    check(!std::ferror(stdin), "tensor read failed");
    if (!scales) {
        for (unsigned i = 0; i < 4; ++i) groups[i].print(names[i]);
        total.print("attention");
        return;
    }
    groups[0].print("text");
    groups[1].print("mtp");
    total.print("scales");
    std::printf("no exceptions HMU2=%zu top2=%zu patches=%zu\n", old_clean, clean, patches);
}

int main(int argc, char **argv) try {
    tests();
    if (argc == 2 && !std::strcmp(argv[1], "scales")) census(true);
    else if (argc == 2 && !std::strcmp(argv[1], "bf16")) census(false);
    else check(argc == 1, "usage: probe [scales|bf16]");
    std::puts("PASS");
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
