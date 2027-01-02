struct Snapshot {
    Planes merged;
    std::vector<uint32_t> tail,packed,seq;
    unsigned gs=0,ag=0,mask=0;
    hm_engine_status_t status=HM_ENGINE_OK;
    Snapshot(unsigned n):merged(n),tail(n,poison),packed(n,poison){}
};
static void packet_test(unsigned bs,unsigned d,unsigned pos,bool greedy,bool compact,unsigned fault) {
    constexpr uint32_t k=1024;
    unsigned n=bs*8*k;
    packet.resize(size_t(n)*24);
    for(unsigned rk=0;rk<3;++rk) for(unsigned r=0;r<bs*8;++r) for(unsigned i=0;i<k;++i){
        unsigned p=r*k+i;
        uint32_t id=rk*43104u+((i+r*73u)%43104u);
        float val=float(int((r*71+i+rk*41)%13)-6);
        if(i==0 && rk==2 && fault!=6) val=90.f;
        if(r%8>=d || (fault==5 && r==0) || (fault==7 && r==1)) {id=UINT32_MAX;val=-INFINITY;}
        if(fault==8 && r==0 && i==26) val=fp(1);
        if(fault==9 && r==1 && i>0) id=UINT32_MAX;
        memcpy(packet.data()+rk*n*8+p*4,&id,4);
        memcpy(packet.data()+rk*n*8+(n+p)*4,&val,4);
    }
    auto run_one=[&](bool v8){
        Snapshot obs(n);
        Engine e;
        std::vector<SeqState> seq(bs);
        e.slot_seq.resize(bs);
        e.w.dspine2=std::make_unique<ModelWeights::Dspine2W>();
        e.suffix_limit=0; e.dspine2_min_cum_prob=0.05f;
        e.rdma_zero_copy=compact; e.w.head_rows=43104; e.w.head_off=43104;
        e.cfg.rank=1; e.fabric.connected=true;
        e.fabric.peer_link[0]=0;e.fabric.peer_link[2]=1;
        e.dspine2_pkt_local_pin=packet.data()+n*8;
        e.dspine2_merged_ids_pin=obs.merged.id.data();e.dspine2_merged_vals_pin=obs.merged.val.data();
        e.dspine2_step_ids_pin=obs.tail.data();e.dspine2_compact_ids_pin=obs.packed.data();
        Dspine2Batch batch;
        for(unsigned b=0;b<bs;b++){
            unsigned slot=bs-1-b;
            auto &s=seq[slot]; s.seq_id=100+slot;s.slot=slot; s.emitted=2;
            s.sp={greedy?0.f:0.8f, b%2?1.f:0.95f,b%2?0u:40u,333+b,0,0,1};
            s.pending_q_sparse.resize(1);s.pending_q_sparse[0].count=13;
            s.pending_draft_count=6;s.pending_drafts[0]=poison;
            e.slot_seq[slot]=&s;
            CHECK(batch.add({0,b?1+(b-1)%d:d,50+b,slot,pos},nullptr,nullptr));
        }
        gathers=agreements=mask_after=0;inject=fault;
        pack_count=tail_count=0;
        obs.status=(v8?old::through_pack:through_pack)(e,batch,greedy,42);
        obs.gs=gathers;obs.ag=agreements;obs.mask=mask_after;
        CHECK(pack_count<=n && tail_count<=n);
        if(!fault && d>1) {
            CHECK(tail_count==size_t(d-1)*bs*k);
            CHECK(compact ? (pack_count>0) : (pack_count==0));
        }
        for(auto &s:seq) {
            obs.seq.insert(obs.seq.end(),{s.pending_draft_count,s.pending_drafts[0],unsigned(s.pending_q_deterministic),unsigned(s.pending_q_sparse.size())});
            for(auto &q:s.pending_q_sparse){
                CHECK(q.count<=k);
                obs.seq.push_back(q.count);
                for(unsigned i=0;i<q.count;i++){
                    auto raw=std::bit_cast<uint64_t>(q.probs[i]);
                    obs.seq.insert(obs.seq.end(),{q.ids[i],uint32_t(raw),uint32_t(raw>>32)});
                }
            }
        }
        return obs;
    };
    auto ref=run_one(true),got=run_one(false);
    CHECK(got.gs==1 && got.gs==ref.gs && got.ag==ref.ag && got.mask==ref.mask);
    CHECK(got.status==ref.status && ref.seq==got.seq);
    CHECK(ref.tail==got.tail && ref.packed==got.packed);
    auto want=HM_ENGINE_OK;
    if(fault==1||fault==2) want=HM_ENGINE_E_RDMA;
    if(fault==3||fault==4) want=HM_ENGINE_E_PROTOCOL;
    if(fault==5||fault==7) want=HM_ENGINE_E_HIP;
    CHECK(got.status==want);
    Planes blank(n);
    for(unsigned r=0;r<bs*8;r++){
        if(r%8<d) CHECK(got.merged.same(ref.merged,r*k,k));
        else CHECK(got.merged.same(blank,r*k,k));
    }
}
static void protocol(){
    Engine e;
    uint8_t dummy[8]{}; uint32_t id=0; float value=0;
    e.dspine2_pkt_local_pin=dummy;gathers=0;
    for(unsigned d:{0u,9u}) CHECK(dspine2_allgather_topk(e,nullptr,nullptr,1,1,&id,&value,false,true,d)==HM_ENGINE_E_INVALID);
    CHECK(dspine2_allgather_topk(e,nullptr,nullptr,129,1024,&id,&value,false,true,8)==HM_ENGINE_E_CAPACITY);
    CHECK(gathers==0);
    unsigned cases=0;
    for(unsigned d=1;d<=8;d++) for(unsigned pos:{0u,1u,7u,8u}) for(bool greedy:{false,true}) for(bool compact:{false,true}) {
        packet_test(pos==8 && d==8?16:3,d,pos,greedy,compact,0);
        cases++;
    }
    for(unsigned f=1;f<=9;f++) {packet_test(3,8,7,false,true,f); cases++;}
    printf("PASS production gather-to-pack pairs=%u depths=1..8 pos=0,1,7,8 rank=1 plus three pre-gather rejection checks\n",cases);
}
