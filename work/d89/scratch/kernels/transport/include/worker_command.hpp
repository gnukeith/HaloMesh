#pragma once

#include "halomesh_transport.h"

// Worker command receive only. Rank zero must use the ordinary eager exchange.
extern "C" hm_transport_status_t hm_rdma_exchange_idle_worker(
    hm_rdma_engine_t *engine, hm_rdma_inline_exchange_t *exchange, uint64_t timeout_ns,
    uint32_t step_command);
