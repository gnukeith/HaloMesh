#include "runtime_internal.hpp"
#include <hip/hip_runtime.h>

namespace hmrt {

// HIP 7.2 retains the parameter arrays after graph instantiation. Keep them
// immutable and alive until every graph using this signal bank is destroyed.
struct CpProgram::MemoryOps {
    hipStreamBatchMemOpParams ops[kCpOps][3]{};
};

CpProgram::CpProgram() {
    unsigned i = 0;
    calls[i++] = {kHidden,false};
    for (int layer = 0; layer < kLayers; ++layer) {
        if (is_engram_layer(layer)) {
            calls[i++] = {0,false,layer == 1 ? 0 : 1};
            calls[i++] = {5*kHidden,true};
        }
        calls[i++] = {kHidden,false};
        calls[i++] = {kHidden,true};
    }
}

CpProgram::~CpProgram() {
    for (auto &graph : graphs) graph.reset();
    if (!context) return;
    for (auto &c : calls)
        for (auto *signal : {c.acquired,c.ready,c.done})
            if (signal) report_cleanup(hipFree(signal));
    if (slots) report_cleanup(hipHostFree(slots));
}

hm_engine_status_t CpProgram::init() {
    int device, supported, version;
    void *get_context = nullptr;
    hipCtx_t ctx = nullptr;
    if (hipGetDevice(&device) != hipSuccess ||
        hipDeviceGetAttribute(&supported,hipDeviceAttributeCanUseStreamWaitValue,device) != hipSuccess ||
        !supported || hipRuntimeGetVersion(&version) != hipSuccess ||
        hipGetProcAddress("hipCtxGetCurrent",&get_context,version,0,nullptr) != hipSuccess ||
        !get_context || reinterpret_cast<hipError_t(*)(hipCtx_t *)>(get_context)(&ctx) != hipSuccess ||
        !ctx) return HM_ENGINE_E_HIP;
    context = ctx;
    void *mapped = nullptr;
    if (hipHostMalloc(&slots,sizeof(CpBuffers)*kCpOps,hipHostMallocMapped | hipHostMallocCoherent)
            != hipSuccess || hipHostGetDevicePointer(&mapped,slots,0) != hipSuccess || mapped != slots)
        return HM_ENGINE_E_HIP;
    // HIP allocates one HSA signal per allocation. An array is not a signal.
    auto allocate = [](uint64_t **signal) {
        return hipExtMallocWithFlags(reinterpret_cast<void **>(signal),sizeof(uint64_t),
                                     hipMallocSignalMemory) == hipSuccess;
    };
    memops = std::make_unique<MemoryOps>();
    for (unsigned i = 0; i < kCpOps; ++i) {
        auto &c = calls[i];
        if (!allocate(&c.done) || (c.cols && (!allocate(&c.ready) || !allocate(&c.acquired))))
            return HM_ENGINE_E_HIP;
        auto *ops = memops->ops[i];
        auto wait = [](hipStreamBatchMemOpParams &op, uint64_t *signal) {
            op.operation = hipStreamMemOpWaitValue64;
            op.waitValue.address = signal;
            op.waitValue.value64 = 1;
            op.waitValue.flags = hipStreamWaitValueGte;
        };
        if (c.cols) {
            wait(ops[0],c.acquired);
            ops[1].operation = hipStreamMemOpWriteValue64;
            ops[1].writeValue.address = c.ready;
            ops[1].writeValue.value64 = 1;
        }
        wait(ops[2],c.done);
    }
    return HM_ENGINE_OK;
}

// Splice one memory operation into the active capture and make the next GPU
// command depend on it. A GTE wait releases on failure too. The *next* kernel
// must require exact equality before dereferencing a transport address.
// One op per node: the ops of a batch node carry no ordering against each
// other, so the ready doorbell must never share a node with the wait it
// unblocks, or the host could wait for a write the GPU never reaches.
bool CpProgram::wait_node(void *stream, unsigned index, unsigned op) {
    hipBatchMemOpNodeParams params{static_cast<hipCtx_t>(context),1u,
                                   memops->ops[index]+op,0};
    auto s = static_cast<hipStream_t>(stream);
    hipStreamCaptureStatus status;
    hipGraph_t graph;
    hipGraphNode_t node;
    const hipGraphNode_t *deps = nullptr;
    size_t count = 0;
    return hipStreamGetCaptureInfo_v2(s,&status,nullptr,&graph,&deps,&count) == hipSuccess &&
           status == hipStreamCaptureStatusActive && count &&
           hipGraphAddBatchMemOpNode(&node,graph,deps,count,&params) == hipSuccess &&
           hipStreamUpdateCaptureDependencies(s,&node,1,hipStreamSetCaptureDependencies) == hipSuccess;
}

hm_engine_status_t CpProgram::wait_engram(Engine &e, int layer, const uint64_t **guard) {
    if (cursor >= kCpOps || calls[cursor].engram != layer) return HM_ENGINE_E_PROTOCOL;
    *guard = calls[cursor].done;
    return wait_node(e.stream,cursor++,2) ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
}

hm_engine_status_t CpProgram::reduce(Engine &e, const void *input, uint16_t *output,
                                     unsigned count, bool fp32) {
    if (cursor >= kCpOps || !input || !output) return HM_ENGINE_E_PROTOCOL;
    unsigned i = cursor++;
    auto &c = calls[i];
    auto *slot = slots+i;
    if (!c.cols || c.cols*rows != count || c.fp32 != fp32) return HM_ENGINE_E_PROTOCOL;
    if (!wait_node(e.stream,i,0) ||
        !ops::cp_transfer(slot,c.acquired,input,nullptr,count*(fp32 ? 4 : 2)) ||
        !wait_node(e.stream,i,1) ||
        !wait_node(e.stream,i,2) ||
        !ops::cp_transfer(slot,c.done,nullptr,output,count*2))
        return HM_ENGINE_E_HIP;
    return HM_ENGINE_OK;
}

hm_engine_status_t CpProgram::progress(Engine &e) {
    // A ready signal follows all earlier result reads on the same stream.
    // With at least two transport slots the worker can safely acquire one ahead.
    auto fail = [&](unsigned i, hm_engine_status_t status) {
        e.fabric_fatal = true;
        for (; i < kCpOps; ++i) {
            auto &c = calls[i];
            if (c.acquired) __atomic_store_n(c.acquired,HM_RDMA_SIGNAL_ERROR,__ATOMIC_RELEASE);
            __atomic_store_n(c.done,HM_RDMA_SIGNAL_ERROR,__ATOMIC_RELEASE);
        }
        return status;
    };
    for (unsigned i = 0; i < kCpOps; ++i) {
        if (aborted.load(std::memory_order_acquire)) return fail(i,HM_ENGINE_E_HIP);
        auto &c = calls[i];
        if (!c.cols) {
            if (!prefetch || !prefetch->wait(c.engram,rows)) return fail(i,HM_ENGINE_E_LOAD);
            __atomic_store_n(c.done,1,__ATOMIC_RELEASE);
            continue;
        }
        hm_rdma_collective_t wire{};
        const unsigned elems = rows*c.cols;
        auto mode = bf16_mode(elems,c.fp32);
        if (hm_rdma_engine_acquire_ex(e.fabric.rdma,elems*4,mode,0,0,0,&wire) != HM_TRANSPORT_OK)
            return fail(i,HM_ENGINE_E_RDMA);
        auto *result = hm_rdma_collective_result_storage(e.fabric.rdma,&wire);
        if (!wire.tx || !result || wire.input_bytes != elems*(c.fp32 ? 4u : 2u) ||
            wire.input_dtype != (c.fp32 ? HM_RDMA_DTYPE_FP32 : HM_RDMA_DTYPE_BF16) ||
            wire.output_bytes != elems*2 || wire.output_dtype != HM_RDMA_DTYPE_BF16)
            return fail(i,HM_ENGINE_E_PROTOCOL);
        slots[i] = {wire.tx,result};
        __atomic_store_n(c.acquired,1,__ATOMIC_RELEASE);
        if (!wait_ready(c.ready,1,&aborted) || !valid_signal(__atomic_load_n(c.ready,__ATOMIC_ACQUIRE),1))
            return fail(i,HM_ENGINE_E_HIP);
        if (hm_rdma_allreduce_signal(e.fabric.rdma,&wire,c.done,1) != HM_TRANSPORT_OK ||
            !valid_signal(__atomic_load_n(c.done,__ATOMIC_ACQUIRE),1) || wire.result != result)
            return fail(i,HM_ENGINE_E_RDMA);
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t CpProgram::replay(Engine &e, unsigned shape, EngramPrefetch::Job &job) {
    using Worker = Engine::PrefillWorker;
    auto &w = e.worker;
    if (shape >= graphs.size() || !graphs[shape].exec || e.fabric_slots < 2 ||
        !w.thread.joinable() || w.state.load() != Worker::Idle) return HM_ENGINE_E_PROTOCOL;
    rows = kDecodeRows[shape];
    prefetch = &job;
    aborted.store(false);
    for (auto &c : calls)
        for (auto *signal : {c.acquired,c.ready,c.done})
            if (signal) __atomic_store_n(signal,0,__ATOMIC_RELEASE);
    w.state.store(Worker::Graph);
    w.state.notify_one();
    auto status = graphs[shape].replay(e.stream);
    if (status != HM_ENGINE_OK) aborted.store(true);
    w.state.wait(Worker::Graph);
    if (status == HM_ENGINE_OK) status = w.status;
    w.state.store(Worker::Idle);
    w.state.notify_one();
    if (status != HM_ENGINE_OK) e.fabric_fatal = true;
    return status;
}

} // namespace hmrt
