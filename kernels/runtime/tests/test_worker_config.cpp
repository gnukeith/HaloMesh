#include "worker_config.hpp"

#include <array>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

void append_log(const char *fmt, ...) {
    const char *fd_text = std::getenv("TEST_LOG_FD");
    if (!fd_text) return;
    int fd = std::atoi(fd_text);
    char buffer[1024];
    va_list args;
    va_start(args, fmt);
    int len = std::vsnprintf(buffer, sizeof(buffer), fmt, args);
    va_end(args);
    if (len <= 0) return;
    size_t remaining = size_t(len) < sizeof(buffer) ? size_t(len) : sizeof(buffer) - 1;
    const char *cursor = buffer;
    while (remaining) {
        ssize_t written = write(fd, cursor, remaining);
        if (written <= 0) break;
        cursor += written;
        remaining -= size_t(written);
    }
}

void append_kv(const char *key, const char *value) {
    append_log("%s=%s\n", key, value ? value : "<null>");
}

std::string read_all(int fd) {
    std::string text;
    char buffer[4096];
    while (true) {
        ssize_t count = read(fd, buffer, sizeof(buffer));
        if (count <= 0) break;
        text.append(buffer, size_t(count));
    }
    return text;
}

struct RunResult {
    int code = -1;
    std::string stderr_text;
    std::string log;
};

using Env = std::vector<std::pair<std::string, std::string>>;

RunResult run_case(const Env &env) {
    int err_pipe[2] = {-1, -1};
    int log_pipe[2] = {-1, -1};
    if (pipe(err_pipe) != 0 || pipe(log_pipe) != 0) {
        std::perror("pipe");
        std::exit(1);
    }
    pid_t pid = fork();
    if (pid < 0) {
        std::perror("fork");
        std::exit(1);
    }
    if (pid == 0) {
        close(err_pipe[0]);
        close(log_pipe[0]);
        dup2(err_pipe[1], STDERR_FILENO);
        close(err_pipe[1]);
        static constexpr const char *kCleared[] = {
            "HALOMESH_INDEX", "HALOMESH_TEXT", "HALOMESH_MTP", "HALOMESH_VISION",
            "HALOMESH_TEXT_BYTES", "HALOMESH_MTP_BYTES", "HALOMESH_VISION_BYTES",
            "HALOMESH_GGUF_SHARDS", "HALOMESH_VERIFY", "HALOMESH_KEY", "HALOMESH_LINK0",
            "HALOMESH_LINK1", "HALOMESH_RANK", "HALOMESH_NODE_ID", "HALOMESH_QPS",
            "HALOMESH_TIMEOUT_MS", "HALOMESH_ENGRAM1", "HALOMESH_ENGRAM14",
            "HALOMESH_TOKEN_MAP", "HALOMESH_ENGRAM_HOT", "HALOMESH_KV_POOL",
            "HALOMESH_HOT_CACHE", "HALOMESH_LOAD_DEPTH",
        };
        for (const char *name : kCleared) unsetenv(name);
        char fd_text[32];
        std::snprintf(fd_text, sizeof(fd_text), "%d", log_pipe[1]);
        setenv("TEST_LOG_FD", fd_text, 1);
        for (const auto &[name, value] : env) setenv(name.c_str(), value.c_str(), 1);
        int code = run_configured_rank(hm_engine_run_worker_loop);
        _exit(code);
    }
    close(err_pipe[1]);
    close(log_pipe[1]);
    RunResult result;
    result.stderr_text = read_all(err_pipe[0]);
    result.log = read_all(log_pipe[0]);
    close(err_pipe[0]);
    close(log_pipe[0]);
    int status = 0;
    if (waitpid(pid, &status, 0) != pid) {
        std::perror("waitpid");
        std::exit(1);
    }
    result.code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return result;
}

void require(bool ok, const char *what) {
    if (ok) return;
    std::fprintf(stderr, "test_worker_config: %s\n", what);
    std::exit(1);
}

void require_contains(const std::string &text, const std::string &needle, const char *what) {
    if (text.find(needle) != std::string::npos) return;
    std::fprintf(stderr, "test_worker_config: %s\nmissing: %s\nin:\n%s\n", what, needle.c_str(),
                 text.c_str());
    std::exit(1);
}

Env base_env() {
    return {
        {"HALOMESH_KEY", "rdma.key"},
        {"HALOMESH_LINK0", "rdma0:eth0:192.0.2.1:192.0.2.2:0:0:1"},
        {"HALOMESH_LINK1", "rdma1:eth1:192.0.2.1:192.0.2.3:1:0:1"},
    };
}

void add_gguf(Env &env, const std::string &raw) {
    env.emplace_back("HALOMESH_GGUF_SHARDS", raw);
}

std::vector<std::string> shard_paths(size_t count, const std::string &suffix) {
    std::vector<std::string> paths;
    for (size_t i = 0; i < count; ++i)
        paths.push_back("/a/" + std::to_string(i) + suffix);
    return paths;
}

std::string join_shards(const std::vector<std::string> &paths) {
    std::string raw;
    for (size_t i = 0; i < paths.size(); ++i) {
        if (i) raw += ',';
        raw += paths[i];
    }
    return raw;
}

void expect_reject(const char *name, const Env &env, const char *needle) {
    RunResult result = run_case(env);
    if (result.code != 2 || !result.log.empty() ||
        result.stderr_text.find(needle) == std::string::npos) {
        std::fprintf(stderr, "test_worker_config: %s code=%d log=[%s] stderr=[%s]\n", name,
                     result.code, result.log.c_str(), result.stderr_text.c_str());
        std::exit(1);
    }
}

} // namespace

extern "C" {
hm_engine_status_t hm_engine_create(const hm_engine_config_t *cfg, hm_engine_t **out) {
    if (!cfg || !out) return HM_ENGINE_E_INVALID;
    *out = reinterpret_cast<hm_engine_t *>(0x1);
    append_log("create abi=%u rank=%u world=%u\n", cfg->abi_version, cfg->rank, cfg->world_size);
    append_kv("create.index", cfg->index_path);
    append_kv("create.tokenizer", cfg->tokenizer_path);
    return cfg->abi_version == HM_ENGINE_ABI_VERSION ? HM_ENGINE_OK : HM_ENGINE_E_ABI;
}

hm_engine_status_t hm_engine_load_shards(hm_engine_t *, const hm_load_shards_req_t *req,
                                         hm_load_shards_out_t *) {
    if (!req) return HM_ENGINE_E_INVALID;
    append_log("load gguf_count=%u text=%s mtp=%s vision=%s bytes=%llu,%llu,%llu verify=%u\n",
               req->gguf_count, req->text_path ? req->text_path : "<null>",
               req->mtp_path ? req->mtp_path : "<null>",
               req->vision_path ? req->vision_path : "<null>",
               static_cast<unsigned long long>(req->expected_bytes[0]),
               static_cast<unsigned long long>(req->expected_bytes[1]),
               static_cast<unsigned long long>(req->expected_bytes[2]), req->verify_blake3);
    for (uint32_t i = 0; i < req->gguf_count && i < 6; ++i) {
        char key[32];
        std::snprintf(key, sizeof(key), "load.gguf%u", i);
        append_kv(key, req->gguf_paths ? req->gguf_paths[i] : nullptr);
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t hm_engine_connect_fabric(hm_engine_t *, const hm_runtime_fabric_config_t *fc) {
    if (!fc) return HM_ENGINE_E_INVALID;
    append_log("fabric abi=%u node=%u qps=%u\n", fc->abi_version, fc->node_id, fc->qps_per_peer);
    append_kv("fabric.key", fc->key_path);
    return HM_ENGINE_OK;
}

hm_engine_status_t hm_engine_run_worker_loop(hm_engine_t *) { return HM_ENGINE_OK; }
void hm_engine_destroy(hm_engine_t *) {}
}

int main() {
    std::array<std::string, kGgufParts> parsed{};
#if HM_NEMO_NANO
    static_assert(kGgufParts == 2);
    require(parse_gguf_shards(" a , b ", &parsed), "parse trims two paths");
    require(parsed[0] == "a" && parsed[1] == "b", "parsed path contents");
    require(!parse_gguf_shards("a", &parsed), "reject one path");
    require(!parse_gguf_shards("a,b,c", &parsed), "reject three paths");
    require(!parse_gguf_shards("a,b,c,d,e,f", &parsed), "reject six paths");
    require(!parse_gguf_shards("a,", &parsed), "reject trailing comma");
    require(!parse_gguf_shards(",b", &parsed), "reject leading comma");
    require(!parse_gguf_shards("a,a", &parsed), "reject duplicate path");
#else
    static_assert(kGgufParts == 6);
    require(parse_gguf_shards(" a , b ,c,d,e,f ", &parsed), "parse trims six paths");
    require(parsed[0] == "a" && parsed[5] == "f", "parsed path contents");
    require(!parse_gguf_shards("a,b,c,d,e", &parsed), "reject five paths");
    require(!parse_gguf_shards("a,b,c,d,e,f,g", &parsed), "reject seven paths");
    require(!parse_gguf_shards("a,,c,d,e,f", &parsed), "reject empty path");
    require(!parse_gguf_shards("a,b,c,d,e,", &parsed), "reject trailing comma");
    require(!parse_gguf_shards(",b,c,d,e,f", &parsed), "reject leading comma");
    require(!parse_gguf_shards("a,a,c,d,e,f", &parsed), "reject duplicate path");
#endif

    Env gguf_env = base_env();
    auto good_paths = shard_paths(kGgufParts, ".gguf");
    std::string spaced_paths;
    for (size_t i = 0; i < good_paths.size(); ++i) {
        if (i) spaced_paths += ',';
        spaced_paths += (i == 0 || i + 1 == good_paths.size()) ? " " + good_paths[i] + " "
                                                                : good_paths[i];
    }
    add_gguf(gguf_env, spaced_paths);
    gguf_env.emplace_back("HALOMESH_RANK", "2");
    gguf_env.emplace_back("HALOMESH_NODE_ID", "2");
    RunResult result = run_case(gguf_env);
    require(result.code == 0, "valid GGUF exits zero");
    require(result.stderr_text.empty(), "valid GGUF stderr empty");
    require_contains(result.log, "create abi=4 rank=2 world=3\n", "GGUF create ABI");
    require_contains(result.log, "create.index=<null>\n", "GGUF has no legacy index");
    require_contains(result.log, "create.tokenizer=<null>\n", "GGUF has no legacy tokenizer");
    std::string load_line =
        "load gguf_count=" + std::to_string(kGgufParts) +
        " text=<null> mtp=<null> vision=<null> bytes=0,0,0 verify=0\n";
    require_contains(result.log, load_line, "GGUF load request fields");
    for (size_t i = 0; i < kGgufParts; ++i) {
        char key[64];
        std::snprintf(key, sizeof(key), "load.gguf%zu=/a/%zu.gguf\n", i, i);
        require_contains(result.log, key, "GGUF ordered shard path");
    }
#if HM_NEMO_NANO
    require(result.log.find("load.gguf2") == std::string::npos,
            "Nano GGUF load must contain exactly two paths");
#endif
    require_contains(result.log, "fabric abi=4 node=2 qps=2\n", "GGUF fabric config");

    Env legacy_env = base_env();
    legacy_env.emplace_back("HALOMESH_INDEX", "/idx");
    legacy_env.emplace_back("HALOMESH_TEXT", "/text");
    legacy_env.emplace_back("HALOMESH_MTP", "/mtp");
    legacy_env.emplace_back("HALOMESH_VISION", "/vision");
    legacy_env.emplace_back("HALOMESH_TEXT_BYTES", "11");
    legacy_env.emplace_back("HALOMESH_MTP_BYTES", "22");
    legacy_env.emplace_back("HALOMESH_VISION_BYTES", "33");
    legacy_env.emplace_back("HALOMESH_VERIFY", "1");
    result = run_case(legacy_env);
    require(result.code == 0, "legacy exits zero");
    require_contains(result.log, "create abi=4 rank=1 world=3\n", "legacy create ABI");
    require_contains(result.log, "create.index=/idx\n", "legacy index preserved");
    require_contains(result.log,
                     "load gguf_count=0 text=/text mtp=/mtp vision=/vision bytes=11,22,33 verify=1\n",
                     "legacy load request fields");
    require(result.log.find("load.gguf") == std::string::npos, "legacy has no GGUF paths");

    Env blank_gguf_legacy = legacy_env;
    add_gguf(blank_gguf_legacy, " \t\r\n ");
    result = run_case(blank_gguf_legacy);
    require(result.code == 0, "blank GGUF preserves legacy");
    require_contains(result.log, "load gguf_count=0 text=/text", "blank GGUF legacy load");

    const std::string expected_count = std::to_string(kGgufParts);
    const std::string count_needle = "must list " + expected_count;
    const std::string distinct_needle = expected_count + " nonempty distinct";
    const std::string valid_plain = join_shards(shard_paths(kGgufParts, ""));

    Env env;
    env = base_env();
    add_gguf(env, join_shards(shard_paths(kGgufParts - 1, "")));
    expect_reject("too few GGUF paths", env, count_needle.c_str());

    env = base_env();
    add_gguf(env, join_shards(shard_paths(kGgufParts + 1, "")));
    expect_reject("too many GGUF paths", env, count_needle.c_str());

#if HM_NEMO_NANO
    env = base_env();
    add_gguf(env, "/a/0,/a/1,/a/2,/a/3,/a/4,/a/5");
    expect_reject("six GGUF paths on Nano", env, count_needle.c_str());
#else
    env = base_env();
    add_gguf(env, "/a/0,/a/1");
    expect_reject("two GGUF paths on default", env, count_needle.c_str());
#endif

    auto bad = shard_paths(kGgufParts, "");
    bad[1].clear();
    env = base_env();
    add_gguf(env, join_shards(bad));
    expect_reject("empty GGUF segment", env, distinct_needle.c_str());

    env = base_env();
    add_gguf(env, valid_plain + ",");
    expect_reject("trailing GGUF comma", env, distinct_needle.c_str());

    bad = shard_paths(kGgufParts, "");
    bad[1] = " ";
    env = base_env();
    add_gguf(env, join_shards(bad));
    expect_reject("whitespace GGUF segment", env, distinct_needle.c_str());

    bad = shard_paths(kGgufParts, "");
    bad[1] = bad[0];
    env = base_env();
    add_gguf(env, join_shards(bad));
    expect_reject("duplicate GGUF path", env, distinct_needle.c_str());

    env = base_env();
    add_gguf(env, valid_plain);
    env.emplace_back("HALOMESH_INDEX", "/idx");
    env.emplace_back("HALOMESH_TEXT", "/text");
    expect_reject("GGUF with legacy index and text", env, "cannot be combined");

    env = base_env();
    add_gguf(env, valid_plain);
    env.emplace_back("HALOMESH_MTP", "/mtp");
    expect_reject("GGUF with legacy mtp", env, "cannot be combined");

    env = base_env();
    add_gguf(env, valid_plain);
    env.emplace_back("HALOMESH_TEXT_BYTES", "1");
    expect_reject("GGUF with legacy byte expectation", env, "cannot be combined");

    env = base_env();
    expect_reject("missing shard configuration", env, "set HALOMESH_GGUF_SHARDS");

    env = base_env();
    env.emplace_back("HALOMESH_INDEX", "/idx");
    expect_reject("partial legacy configuration", env, "set HALOMESH_GGUF_SHARDS");

    env = base_env();
    add_gguf(env, "   ");
    expect_reject("blank GGUF without legacy", env, "set HALOMESH_GGUF_SHARDS");

    std::printf("test_worker_config: all checks passed\n");
    return 0;
}
