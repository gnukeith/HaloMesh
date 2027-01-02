// E2 harness: token IDs -> E1 residual streams -> layer-0 wide read + RMSNorm.
// Uses E1's embed.hpp unchanged and M's loader unchanged.
#include "embed.hpp"
#include "me2_read.hpp"

#include <charconv>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace hml5;

namespace {

bool want(int argc, char **argv, int *i, const char *flag) {
    if (*i + 1 < argc && std::string_view(argv[*i]) == flag) { ++*i; return true; }
    return false;
}

std::vector<uint32_t> parse_ids(int argc, char **argv, int from) {
    std::vector<uint32_t> ids;
    for (int i = from; i < argc; ++i) {
        std::string_view arg(argv[i]);
        uint32_t id = 0;
        auto end = arg.data() + arg.size();
        auto parsed = std::from_chars(arg.data(), end, id);
        if (parsed.ec != std::errc{} || parsed.ptr != end) throw std::runtime_error("invalid ID");
        ids.push_back(id);
    }
    return ids;
}

void emit(const std::vector<uint16_t> &words) {
    if (!words.empty() && std::fwrite(words.data(), 2, words.size(), stdout) != words.size())
        throw std::runtime_error("write");
    if (std::fflush(stdout) != 0) throw std::runtime_error("flush");
}

}  // namespace

int main(int argc, char **argv) try {
    Loader l;
    auto check = [&](Status status) {
        if (status != ST_OK) throw std::runtime_error(std::string(status_name(status)) + " " + l.err);
    };

    std::string stage = "normed", streams_path, mutant, alt;
    int i = 1;
    bool headers = false, describe = false;
    for (; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--headers") { headers = true; ++i; break; }
        if (std::string_view(argv[i]) == "--describe") { describe = true; continue; }
        if (want(argc, argv, &i, "--stage")) { stage = argv[i]; continue; }
        if (want(argc, argv, &i, "--streams-file")) { streams_path = argv[i]; continue; }
        if (want(argc, argv, &i, "--mutant")) { mutant = argv[i]; continue; }
        if (want(argc, argv, &i, "--alt")) { alt = argv[i]; continue; }
        break;
    }

    me2::Cfg cfg;
    if (!mutant.empty()) {
        if (mutant == "ties-away") cfg.mix_ties_away = true;
        else if (mutant == "mix-fp32") cfg.mix_keep_fp32 = true;
        else if (mutant == "stream-order") cfg.stream_order = true;
        else if (mutant == "sum-order") cfg.sum_reverse = true;
        else if (mutant == "scale-all") cfg.scale_all = true;
        else if (mutant == "scale-first") cfg.scale_first = true;
        else if (mutant == "zero-read") cfg.zero_read = true;
        else if (mutant == "zero-norm") cfg.zero_norm = true;
        else if (mutant == "wrong-connection") cfg.wrong_connection = true;
        else throw std::runtime_error("unknown mutant");
    }
    if (!alt.empty()) {
        if (alt == "norm") cfg.norm_mode = 1;
        else if (alt == "rsqrt") cfg.rsqrt_mode = 1;
        else if (alt == "fma") cfg.read_mode = 1;
        else throw std::runtime_error("unknown alternate");
    }

    check(l.load_spec_file("params.json"));
    check(l.build_expected());
    if (headers) {
        for (int k = i; k < argc; ++k) check(l.add_shard(argv[k]));
    } else {
        check(l.add_shard("mini.safetensors"));
    }
    check(l.parse_all());
    check(l.bind_all());
    check(l.verify_completeness());
    check(l.shard_ranks(3));
    check(l.verify_spans());

    if (headers) {
        if (l.census.payload_bytes_present) throw std::runtime_error("expected headers only");
        std::printf("headers=%zu tensors=%zu groups=%zu spans=%zu embedding_rows",
                    l.shards.size(), l.tensors.size(), l.groups.size(), l.spans.size());
        for (const Span &s : l.spans)
            if (s.op == OP_EMBED) std::printf(" %u+%u", s.start[0], s.lshape[0]);
        std::puts("");
        return 0;
    }

    me2::Glue glue;
    std::string err;
    if (!me2::fetch_glue(l, cfg, &glue, &err)) throw std::runtime_error(err);

    if (describe) {
        std::printf("read_logit %s [%zu] norm_weight %s [%zu]\n", glue.read_name.c_str(),
                    glue.read_logit.size(), glue.norm_name.c_str(), glue.norm_weight.size());
        size_t gdp = 0;
        for (const Span &s : l.spans) {
            const std::string_view name = l.tensor_name(s.tensor);
            if (s.rank != 0 || name.substr(0, 9) != "layers.0.") continue;
            if (s.op >= OP_GDP_WQ && s.op <= OP_GDP_DT_BIAS) ++gdp;
            std::printf("%s %s %s shape[%u,%u] local[%u,%u] start[%u,%u] split=%u repl=%d\n",
                        std::string(name).c_str(), op_name(s.op), dtype_name(s.dtype), s.shape[0],
                        s.shape[1], s.lshape[0], s.lshape[1], s.start[0], s.start[1], s.split_axis,
                        int(bool(s.flags & SP_REPLICATED)));
        }
        std::printf("layer0_gdp_spans_rank0=%zu\n", gdp);
        return 0;
    }

    const size_t dim = l.spec.dim, residuals = l.spec.n_residuals;
    std::vector<uint16_t> streams;
    size_t tokens = 0;
    if (!streams_path.empty()) {
        std::ifstream in(streams_path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot open streams file");
        in.seekg(0, std::ios::end);
        const size_t bytes = size_t(in.tellg());
        in.seekg(0, std::ios::beg);
        if (bytes % (residuals * dim * 2) != 0) throw std::runtime_error("stream blob size");
        tokens = bytes / (residuals * dim * 2);
        if (tokens > (1u << 19) / (residuals * dim)) throw std::length_error("batch too large");
        streams.resize(bytes / 2);
        in.read(reinterpret_cast<char *>(streams.data()), std::streamsize(bytes));
        if (size_t(in.gcount()) != bytes) throw std::runtime_error("short stream read");
    } else {
        const auto ids = parse_ids(argc, argv, i);
        const TextEmbeddingBF16 table(l);
        streams = table.initial_streams(ids);
        tokens = ids.size();
    }

    if (stage == "streams") { emit(streams); return 0; }
    if (stage != "normed") throw std::runtime_error("unknown stage");

    std::vector<uint16_t> normed;
    me2::read_norm(streams, tokens, residuals, dim, glue, cfg, &normed);
    emit(normed);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
