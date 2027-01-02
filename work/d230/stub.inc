// Supply fully received packets. A request to copy, synchronize or change packet geometry fails.
namespace bound {
using hipStream_t=void*;
enum { hipSuccess=0, hipMemcpyDeviceToHost=2 };
struct Engine : Packet {
    using Packet::Packet;
    void *stream=nullptr;
    B token=0;
    B *dspine2_pkt_local_pin=&token;
    U *dspine2_cand_ids=nullptr,*dspine2_merged_ids_pin=nullptr;
    float *dspine2_cand_vals=nullptr,*dspine2_merged_vals_pin=nullptr;
};
int hipMemcpyAsync(void*,const void*,size_t,int,void*){std::abort();}
bool sync_producer(Engine&,U){std::abort();}
hm_engine_status_t allgather_equal_bytes(Engine &e,const void* pin,size_t n,void* all){
    check(pin==&e.token && all==e.dspine2_pkt_all.data() && n*3==e.dspine2_pkt_all.size()
        && e.dspine2_rank_ids.size()*8==3*n,"wrong receive geometry");
    return HM_ENGINE_OK;
}
}
using namespace bound;
