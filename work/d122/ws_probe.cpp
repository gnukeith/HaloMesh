#include "workspace.cpp"
#include "grouped.hpp"
size_t hm_moe_grouped_scratch_bytes(unsigned m,unsigned k,unsigned h,unsigned e){
 if(!m||m>65535||!k||k%32||k>65536||!h||h%32||h>65536||e<6||e>512)return 0;
 return size_t(m)*(2*(6*k+7*h)+4*(7*(h/32)+7))+sizeof(unsigned)+hm::tile_capacity(m,e)*sizeof(hm::ExpertTile); }
 size_t hm_moe_decode_dedup_scratch_bytes(unsigned m,unsigned k,unsigned h,unsigned e,unsigned t){
 if(!m||m>64||!t||t>8||e<t||e>512||!k||k%32||k>65536||!h||h%32||h>65536)return 0;
 size_t jobs=m*(t+1); return hm::schedule_bytes(m)+jobs*k*sizeof(hm_bf16)+(jobs*h+m*k)/32*68u; }
 namespace hmrt { void EngramPrefetch::stop(){} }
namespace hmrt { struct CpProgram; }
// CpProgram destructor stub can't define without class; disable engine destructor path by pointer? Engine has unique_ptr<CpProgram> destructor requires complete; define minimal destructor? include cp_graph? Instead define Engine::~? Engine has implicit; easier define CpProgram methods? cp_graph.cpp needs hip; skip.
int main(){
 for(bool dfly:{false,true}) for(bool dual:{false,true}) {
  auto *ep=new hmrt::Engine; auto &e=*ep; e.cfg.kv_pool_bytes=size_t(2048)*HM_KV_PAGE_BYTES; e.pingpong=dual;
  e.w.layers.resize(dfly?hmrt::kLayers:hmrt::kLayers+hmrt::kMtpLayers);
  for(unsigned i=0;i<e.w.layers.size();++i){auto&l=e.w.layers[i]; l.experts_count=i<hmrt::kLayers?hmrt::kExperts:hmrt::kMtpExperts; l.experts.resize(l.experts_count+1); l.experts_u2.resize(l.experts_count);}
  if(dfly){e.w.dfly=std::make_unique<hmrt::ModelWeights::DflyW>(); for(auto&l:e.w.dfly->layers) l.experts.resize(hmrt::kMtpExperts);}
  auto b=hmrt::workspace_layout(e);
  std::printf("dfly=%d dual=%d arena=%zu private=%zu grouped=%zu margin300=%lld\n",dfly,dual,b.arena,b.private_lane,b.grouped,(long long)(300u<<20)-(long long)b.private_lane);
 }
}
