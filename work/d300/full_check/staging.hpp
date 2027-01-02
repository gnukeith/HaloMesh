static void staging(){
    Engine e;
    std::vector<uint8_t> local(kDspine2PktBytes);
    e.dspine2_pkt_local_pin=local.data();
    e.dspine2_pkt_all.reserve(3*kDspine2PktBytes);
    e.dspine2_rank_ids.reserve(3*kDspine2MaxP1);
    e.dspine2_rank_vals.reserve(3*kDspine2MaxP1);
    Planes got(kDspine2MaxP1),ref(kDspine2MaxP1);
    unsigned trials=0;
    for(unsigned bs:{16u,1u,8u,2u,4u,1u,16u}){
        for(unsigned k:{16u,16u,1024u}){
            unsigned rows=bs*(k==16?7:8),n=rows*k,depth=k==16?8:1+trials%8;
            unsigned rank=e.cfg.rank=trials%3;
            packet.resize(n*24);
            Planes input(n*3);
            for(unsigned rk=0;rk<3;rk++){
                for(unsigned i=0;i<n;i++) {
                    input.id[rk*n+i]=rk*(k==16?2700u:43104u)+(i+trials)%k;
                    input.val[rk*n+i]=float(int((i*17+rk*31+trials)%29)-14);
                }
                memcpy(packet.data()+8*rk*n,input.id.data()+n*rk,n*4);
                memcpy(packet.data()+8*rk*n+4*n,input.val.data()+n*rk,n*4);
            }
            Planes previous=got;
            ref.merge(input,rows,k,k,k==16,-1);
            gathers=copies=syncs=inject=0;
            if(k==16){
                CHECK(dspine2_allgather_topk(e,input.id.data()+rank*n,input.val.data()+rank*n,rows,k,got.id.data(),got.val.data())==HM_ENGINE_OK);
                CHECK(copies==2 && syncs==1);
            }else{
                memcpy(local.data(),packet.data()+rank*n*8,n*8);
                CHECK(dspine2_allgather_topk(e,nullptr,nullptr,rows,k,got.id.data(),got.val.data(),false,true,depth)==HM_ENGINE_OK);
                CHECK(copies==0 && syncs==0);
            }
            CHECK(gathers==1);
            CHECK(!memcmp(e.dspine2_rank_ids.data(),input.id.data(),n*12));
            CHECK(!memcmp(e.dspine2_rank_vals.data(),input.val.data(),n*12));
            for(unsigned r=0;r<rows;r++) CHECK(got.same(r%8<depth?ref:previous,r*k,k));
            if(n<kDspine2MaxP1) CHECK(got.same(previous,n,kDspine2MaxP1-n));
            ++trials;
        }
    }
    Planes prior=got;
    for(unsigned issue:{10u,11u,12u}){
        inject=issue;
        copies=syncs=gathers=0;
        CHECK(dspine2_allgather_topk(e,ref.id.data(),ref.val.data(),7,16,got.id.data(),got.val.data())==HM_ENGINE_E_HIP);
        CHECK(gathers==0 && prior.same(got,0,kDspine2MaxP1));
    }
    printf("PASS shared staging transitions=%u ordered(default) and pre-synced pass1, three device-boundary errors\n",trials);
}
