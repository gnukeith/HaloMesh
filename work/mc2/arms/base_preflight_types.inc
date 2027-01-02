static constexpr uint32_t kCmdReady = 0x484D5244u;
typedef enum {
    HM_ENGINE_OK = 0,
    HM_ENGINE_E_INVALID = 1,
    HM_ENGINE_E_HIP = 2,
    HM_ENGINE_E_ABI = 3,
    HM_ENGINE_E_RDMA = 4,
    HM_ENGINE_E_LOAD = 5,
    HM_ENGINE_E_BUDGET = 6,
    HM_ENGINE_E_CAPACITY = 7,
    HM_ENGINE_E_TOKENIZER = 8,
    HM_ENGINE_E_PROTOCOL = 9,
    HM_ENGINE_E_NONFINITE = 10
} hm_engine_status_t;
#define HM_RDMA_LINKS 2u
#define HM_RDMA_INLINE_MAX_BYTES 96u
typedef struct hm_rdma_inline_exchange {
    uint8_t local[HM_RDMA_INLINE_MAX_BYTES];
    uint8_t peer[HM_RDMA_LINKS][HM_RDMA_INLINE_MAX_BYTES];
    uint32_t length;
} hm_rdma_inline_exchange_t;
