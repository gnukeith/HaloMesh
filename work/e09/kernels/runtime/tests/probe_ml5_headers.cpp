// Real-header census: binds every published Mistral 5 Flash tensor from the
// supplied safetensors headers alone.  Reads no payload byte.
//
//   probe_ml5_headers <public-dir> [ranks]
#include "../src/hm_ml5/hm_ml5_loader.h"

#include <dirent.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace hml5;

static std::vector<std::string> header_files(const std::string &dir) {
    std::vector<std::string> out;
    DIR *d = ::opendir(dir.c_str());
    if (!d) return out;
    while (struct dirent *e = ::readdir(d)) {
        const std::string n = e->d_name;
        if (n.size() > 11 && n.compare(n.size() - 11, 11, "-header.bin") == 0)
            out.push_back(dir + "/" + n);
    }
    ::closedir(d);
    std::sort(out.begin(), out.end());
    return out;
}

int main(int argc, char **argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <public-dir> [ranks]\n", argv[0]); return 2; }
    const std::string pub = argv[1];
    const uint32_t ranks = argc > 2 ? (uint32_t)std::strtoul(argv[2], nullptr, 10) : 3u;

    Loader L;
    if (L.load_spec_file(pub + "/params.json") != ST_OK) {
        std::fprintf(stderr, "spec: %s (%s)\n", L.err.c_str(), status_name(L.st));
        return 1;
    }
    if (L.build_expected() != ST_OK) {
        std::fprintf(stderr, "expected: %s (%s)\n", L.err.c_str(), status_name(L.st));
        return 1;
    }
    const std::vector<std::string> files = header_files(pub + "/flash");
    if (files.empty()) { std::fprintf(stderr, "no header files under %s/flash\n", pub.c_str()); return 2; }
    for (const std::string &f : files)
        if (L.add_shard(f) != ST_OK) {
            std::fprintf(stderr, "shard: %s (%s)\n", L.err.c_str(), status_name(L.st));
            return 1;
        }
    if (L.parse_all() != ST_OK) {
        std::fprintf(stderr, "parse: %s (%s)\n", L.err.c_str(), status_name(L.st));
        return 1;
    }
    if (L.bind_all() != ST_OK) {
        std::fprintf(stderr, "bind: %s (%s)\n", L.err.c_str(), status_name(L.st));
        return 1;
    }
    if (L.verify_completeness() != ST_OK) {
        std::fprintf(stderr, "completeness: %s (%s)\n", L.err.c_str(), status_name(L.st));
        return 1;
    }
    if (L.shard_ranks(ranks) != ST_OK) {
        std::fprintf(stderr, "shard: %s (%s)\n", L.err.c_str(), status_name(L.st));
        return 1;
    }
    if (L.verify_spans() != ST_OK) {
        std::fprintf(stderr, "verify: %s (%s)\n", L.err.c_str(), status_name(L.st));
        return 1;
    }

    const Census &c = L.census;
    std::printf("shards                 %zu\n", L.shards.size());
    std::printf("pattern groups         %zu\n", L.groups.size());
    std::printf("expected tensors       %llu\n", (unsigned long long)c.expected_tensors);
    std::printf("published tensors      %llu\n", (unsigned long long)c.published_tensors);
    std::printf("published bytes        %llu\n", (unsigned long long)c.published_bytes);
    std::printf("bound / unused / unsup %llu / %llu / %llu\n",
                (unsigned long long)c.bound, (unsigned long long)c.unused,
                (unsigned long long)c.unsupported);
    std::printf("aliases                %llu\n", (unsigned long long)c.aliases);
    std::printf("header bytes read      %llu\n", (unsigned long long)c.header_bytes_read);
    std::printf("payload bytes present  %llu\n", (unsigned long long)c.payload_bytes_present);
    std::printf("descriptor bytes       %llu\n", (unsigned long long)c.descriptor_bytes);
    std::printf("spans                  %llu\n", (unsigned long long)c.spans);
    for (uint32_t r = 0; r < ranks; ++r)
        std::printf("rank %u  bytes %llu  spans %llu  pread runs %llu\n", r,
                    (unsigned long long)c.rank_bytes[r], (unsigned long long)c.rank_spans[r],
                    (unsigned long long)c.rank_runs[r]);
    std::printf("split bytes            %llu\n", (unsigned long long)c.split_bytes);
    std::printf("replicated bytes       %llu (x%u ranks)\n",
                (unsigned long long)c.replicated_bytes, ranks);

    // Per-operation census.
    struct Agg { uint64_t n = 0, bytes = 0, runs = 0; int own = -1; };
    std::map<int, Agg> byop;
    for (const Span &s : L.spans) {
        Agg &a = byop[(int)s.op];
        a.n += 1;
        a.bytes += s.total_bytes;
        a.runs += s.run_count;
        a.own = (s.flags & SP_REPLICATED) ? 0 : (s.split_axis == 2 ? 2 : (s.split_axis == 1 ? 1 : 3));
    }
    std::printf("\n%-26s %8s %16s %10s %s\n", "operation", "spans", "bytes", "runs", "own");
    for (const auto &kv : byop) {
        const char *own = kv.second.own == 0 ? "replicate" : kv.second.own == 1 ? "row"
                          : kv.second.own == 2 ? "col" : "expert";
        std::printf("%-26s %8llu %16llu %10llu %s\n", op_name((OpKind)kv.first),
                    (unsigned long long)kv.second.n, (unsigned long long)kv.second.bytes,
                    (unsigned long long)kv.second.runs, own);
    }

    // Worst strided spans: the real I/O shape of a column split.
    std::vector<const Span *> strided;
    for (const Span &s : L.spans) if (s.run_count > 1) strided.push_back(&s);
    std::sort(strided.begin(), strided.end(),
              [](const Span *a, const Span *b) { return a->run_count > b->run_count; });
    std::printf("\nstrided spans %zu, worst:\n", strided.size());
    for (size_t k = 0; k < strided.size() && k < 5; ++k)
        std::printf("  %-52s rank %u runs %u run_bytes %llu stride %llu\n",
                    std::string(L.tensor_name(strided[k]->tensor)).c_str(), strided[k]->rank,
                    strided[k]->run_count, (unsigned long long)strided[k]->run_bytes,
                    (unsigned long long)strided[k]->run_stride);

    uint64_t unused_bytes = 0, unused_n = 0;
    for (uint32_t id = 0; id < L.tensors.size(); ++id)
        if (L.bindings[id].state == BS_UNUSED) { ++unused_n; unused_bytes += L.tensors[id].abs_hi - L.tensors[id].abs_lo; }
    std::printf("\nunused components: %llu tensors, %llu published bytes\n",
                (unsigned long long)unused_n, (unsigned long long)unused_bytes);
    return 0;
}
