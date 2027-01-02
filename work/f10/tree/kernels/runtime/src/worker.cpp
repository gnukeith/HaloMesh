#include "worker_config.hpp"

int main() {
    return run_configured_rank(hm_engine_run_worker_loop);
}
