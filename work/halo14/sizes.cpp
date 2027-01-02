#include "runtime_internal.hpp"
#include <cstdio>
using namespace hmrt;
int main(){
  std::printf("sizeof(hm_expert)=%zu sizeof(hm_expert_u2)=%zu sizeof(AttentionBatch)=%zu\n", sizeof(hm_expert), sizeof(hm_expert_u2), sizeof(AttentionBatch));
  std::printf("kMaxRows=%d kSpecSnapWinBytes=%zu kSpecSnapCompBytes=%zu kSpecSnapBytes=%zu kSpecQLogitsBytes=%zu\n", kMaxRows, kSpecSnapWinBytes, kSpecSnapCompBytes, kSpecSnapBytes, kSpecQLogitsBytes);
  std::printf("prefix_bytes(true)=%zu prefix_bytes(false)=%zu\n", prefix_bytes(true), prefix_bytes(false));
  std::printf("kAttnBatchRows=%u kAttnBatchWidth=%u kAttnKvBytes=%zu kAttnIdxBytes=%zu kAttnIdxBatchBytes=%zu\n", kAttnBatchRows, kAttnBatchWidth, kAttnKvBytes, kAttnIdxBytes, kAttnIdxBatchBytes);
  std::printf("kGatherBytes=%zu kEngramLandingBytes=%zu kEngramReserve=%zu kEngramEmbedBytes=%zu kEngramKvBytes=%zu\n", kGatherBytes, kEngramLandingBytes, kEngramReserve, kEngramEmbedBytes, kEngramKvBytes);
  std::printf("kTmpF32=%zu kTmpBf16=%zu kIndexLogitsBytes=%zu kSeqPageTableTmpBytes=%zu kParallelDraftWindowBytes=%zu\n", kTmpF32Bytes, kTmpBf16Bytes, kIndexLogitsBytes, kSeqPageTableTmpBytes, kParallelDraftWindowBytes);
  return 0;
}
