import re, os
root='/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/q06/candidate'
src=open(os.path.join(root,'hip/linear.hip')).read().splitlines()
def L(a,b): return '\n'.join(src[a-1:b])
body = '\n'.join([
 L(32,36),          # aliases
 L(40,42),          # U2
 L(44,50),          # expert
 L(52,59),          # valid_matrix/expert
 L(273,278),        # Inputs
 L(315,333),        # decode_weight
 L(793,796),        # finish_hidden
 L(410,472),        # Tile/CompactTile/WeightLoad/fetch/stage
 L(1447,2003),      # grouped scratch/schedule/tile/project/launch/entry points
])
body = re.sub(r'<<<[^>]*>>>', '', body)
prelude = r'''
#define __device__
#define __host__
#define __global__
#define __shared__ static
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __work_group_barrier(x) ((void)0)
#define __builtin_amdgcn_sched_barrier(x) ((void)0)
#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b,c) Acc{}
#define __builtin_rintf(x) rintf(x)
#define __builtin_amdgcn_permlanex16(a,b,c,d,e,f) (b)
#define __builtin_amdgcn_ds_swizzle(u,x) (u)
#define __builtin_amdgcn_update_dpp(a,b,c,d,e,f) (b)
#define __builtin_amdgcn_permlane16(a,b,c,d,e,f) (b)
#define __builtin_amdgcn_perm(a,b,c) 0u
#define __builtin_amdgcn_make_buffer_rsrc(...) nullptr
typedef struct { float x,y,z,w; } float4;
typedef unsigned unsigned4 __attribute__((ext_vector_type(4)));
typedef unsigned unsigned2 __attribute__((ext_vector_type(2)));
static unsigned4 __builtin_amdgcn_raw_buffer_load_b128(void*,int,int,unsigned){return unsigned4{};}
static unsigned2 __builtin_amdgcn_raw_buffer_load_b64(void*,int,int,unsigned){return unsigned2{};}
static unsigned __builtin_amdgcn_raw_buffer_load_b32(void*,int,int,unsigned){return 0;}
struct ScalarDummy{};
typedef struct { unsigned x,y,z,w; } uint4;
typedef struct { unsigned x,y; } uint2;
struct dim3 { unsigned x,y,z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
static dim3 threadIdx{0,0,0}, blockIdx{0,0,0}, gridDim{1,1,1};
#define HM_TARGET_WGPS 16
template <class T> T atomicExch(T *p, T v){ T o=*p; *p=v; return o; }
inline unsigned atomicOr(unsigned *p, unsigned v){ unsigned o=*p; *p|=v; return o; }
inline unsigned atomicAdd(unsigned *p, unsigned v){ unsigned o=*p; *p+=v; return o; }
inline void atomicCAS(unsigned *p, unsigned a, unsigned b){ if(*p==a)*p=b; }
inline void __syncthreads(){}
#include <cmath>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <type_traits>
#include "halomesh_kernels.h"
#define __HIPCC__ 1
using std::isfinite; using std::min; using std::max;
#include "common.hpp"
#include "variants.hpp"
#include "packed.hpp"
#include "grouped.hpp"
#undef __HIPCC__
'''
open('out/tile_syntax.cpp','w').write(prelude + '\nusing namespace hm;\nusing std::isfinite; using std::min; using std::max;\n' + body + '\n')
