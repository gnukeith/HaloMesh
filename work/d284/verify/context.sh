sed -n '3295,3315p' "$t" > peers.inc
sed -n '6981,7311p;7764,8261p' "$t" > neighboring.inc
{
 echo '#include "runtime_internal.hpp"'
 echo '#include <bit>'
 echo '#include <numeric>'
 echo 'namespace hmrt {'
 echo 'using hipStream_t=void*; constexpr int hipMemcpyHostToDevice=1, hipSuccess=0;'
 echo 'static int hipMemsetAsync(void*,int,size_t,hipStream_t){std::abort();}'
 echo 'static int hipMemcpyAsync(void*,const void*,size_t,int,hipStream_t){std::abort();}'
 echo 'hm_engine_status_t run_drafts(Engine&,const DraftBatch&,uint64_t){std::abort();}'
 echo 'hm_engine_status_t run_drafts_budgeted(Engine&,const DraftBatch&,uint64_t,Dspine2DraftBudget&){std::abort();}'
 sed -n '23p;867,934p;1499,1684p' "$s/engine.cpp"
 sed -n '10,19p' "$s/prefix.cpp"
 sed -n '12,19p;24,38p;188,200p;944,999p;1078,1201p;1228,1429p' "$s/spec.cpp"
 sed -n '1097,1371p;1662,1718p' "$s/loader.cpp"
 echo '}'
 echo '#include "workspace.cpp"'
} > context.cpp
{
 echo '#include "runtime_internal.hpp"'
 echo '#include "grouped.hpp"'
 sed -n '36p;81,85p;1447,1453p;2399,2407p' "$r/hip/linear.hip"
} > sizes.cpp
/usr/bin/time -f 'context RSS=%M KiB' "$compiler" "${flags[@]}" -c context.cpp -o context.o
/usr/bin/time -f 'sizes RSS=%M KiB' clang++ "${flags[@]}" -I"$r/hip" -c sizes.cpp -o sizes.o
