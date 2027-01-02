constexpr uint32_t poison=0xdeadc0de;
static float fp(uint32_t u){return std::bit_cast<float>(u);}
struct Planes {
    std::vector<uint32_t> id;
    std::vector<float> val;
    explicit Planes(size_t n):id(n,poison),val(n,fp(poison)){}
    bool same(const Planes &rhs,size_t off,size_t count) const {
        return !memcmp(&id[off],&rhs.id[off],count*4) && !memcmp(&val[off],&rhs.val[off],count*4);
    }
    void merge(const Planes &in,uint32_t rows,uint32_t k,uint32_t out,bool ordered,int depth){
        if(depth<0) old::dspine2_merge_topk(in.id.data(),in.val.data(),rows,k,out,id.data(),val.data(),ordered);
        else dspine2_merge_topk(in.id.data(),in.val.data(),rows,k,out,id.data(),val.data(),ordered,depth);
    }
};
static unsigned packet_cases,active,dead,flag_checks;
static void compare_packet(const Planes &in,uint32_t rows,uint32_t k,uint32_t out,bool ord,bool negative=false) {
    Planes ref(rows*out),blank(rows*out);
    const unsigned initial=_mm_getcsr();
    const unsigned reset=(initial&~63u)|32u;
    _mm_setcsr(reset);
    ref.merge(in,rows,k,out,ord,-1);
    const unsigned full_flags=_mm_getcsr();
    if(negative) ref.val[0]=fp(std::bit_cast<uint32_t>(ref.val[0])^1u);
    for(unsigned d:{0u,1u,2u,3u,4u,5u,6u,7u,8u,9u,UINT32_MAX-1u}){
        Planes got(rows*out);
        unsigned depth=std::min(d,8u);
        unsigned want=full_flags;
        if(depth<8) {
            Planes live=in, ignore(rows*out);
            for(unsigned r=0;r<rows;r++) if(r%8>=depth) for(unsigned rk=0;rk<3;rk++) {
                size_t pos=(rk*rows+r)*k;
                std::fill_n(&live.id[pos],k,1u);
                std::fill_n(&live.val[pos],k,1.f);
            }
            _mm_setcsr(reset);
            ignore.merge(live,rows,k,out,ord,-1);
            want=_mm_getcsr();
        }
        _mm_setcsr(reset);
        dspine2_merge_topk(in.id.data(),in.val.data(),rows,k,out,got.id.data(),got.val.data(),ord,d);
        const unsigned flags=_mm_getcsr();
        if(want!=flags) std::fprintf(stderr,"flags wanted=%x got=%x depth=%u k=%u ordered=%d\n",want,flags,d,k,ord);
        CHECK(want==flags); ++flag_checks;
        for(unsigned r=0;r<rows;r++){
            if(r%8<depth) { CHECK(got.same(ref,r*out,out)); ++active; }
            else { CHECK(got.same(blank,r*out,out)); ++dead; }
        }
    }
    _mm_setcsr(initial);
    ++packet_cases;
}
static void differential(bool negative){
    Rng rnd(162);
    for(auto [k,out]:{std::pair{16u,16u},{21u,40u},{22u,64u},{22u,65u},{22u,66u},{65u,65u},{1024u,1024u},{1025u,1024u},{1024u,1025u}}){
        for(unsigned pat=0;pat<9;pat++){
            unsigned rows=pat==8?128:17;
            Planes a(3*rows*k);
            for(unsigned r=0;r<rows;r++) for(unsigned i=0;i<3*k;i++){
                size_t z=((i/k)*rows+r)*k+i%k;
                a.id[z]=uint32_t(rnd.next()%120000);
                unsigned u=uint32_t(rnd.next());
                switch(pat){
                case 0: a.val[z]=float(int(u%2001)-1000)*0.01f; break;
                case 1: a.val[z]=(u&1)?-0.f:0.f; a.id[z]=u%31; break;
                case 2: a.val[z]=fp(0x3f800000u|(u&0x1fffffu)); break;
                case 3: a.val[z]=fp(0xc0400000u|(u&0x1fffffu)); break;
                case 4: a.val[z]=i<out?1.f:-1.f;break;
                case 5: a.val[z]=fp(u); break;
                case 6: a.val[z]=i%4==0?fp(0x7f800001u):fp(1); a.id[z]=UINT32_MAX;break;
                case 7: a.val[z]=fp(0x3f800000u+(i<20?1024:i<50?1:0));a.id[z]=i<100?0x7fffffffu:i<150?0x00100000u:u%997u;break;
                default: a.val[z]=(i%5==0)?0.f:float(r); if((r%3)==1 && i==k) a.id[z]=0x80000001u;
                }
            }
            for(bool ordered:{false,true}) compare_packet(a,rows,k,out,ordered,negative);
        }
    }
    for(unsigned k:{16u,65u,1024u}){
        const unsigned rows=17;
        Planes a(3*rows*k);
        for(size_t i=0;i<a.id.size();i++){ a.id[i]=i%120000; a.val[i]=float(i%70); }
        for(unsigned r:{0u,1u,2u,3u,4u,5u,6u,7u,8u,15u,16u}) for(unsigned mode=0;mode<10;mode++){
            const size_t p=((mode%3)*rows+r)*k+((mode&1)?k-1:0);
            const uint32_t bits[]={0x7f800001,0x7fc00001,0x7f800000,0xff800000,1,0x807fffff,0x80000000,0x7f800001,0x7f7fffff,0xff7fffff};
            float v=a.val[p];uint32_t id=a.id[p];
            a.val[p]=fp(bits[mode]);
            if(mode==6) a.id[p]=0xfffffffe;
            if(mode==7) a.id[p]=UINT32_MAX;
            compare_packet(a,rows,k,k,k==16);
            a.val[p]=v; a.id[p]=id;
        }
    }
    printf("PASS packets=%u live_rows=%u untouched_rows=%u MXCSR_live_checks=%u\n",packet_cases,active,dead,flag_checks);
}
static void dead_flags(){
    for(unsigned k:{16u,1024u}) for(unsigned u:{1u,0x7f800001u}){
        Planes a(3*8*k),b(8*k),c(8*k);
        std::fill(a.id.begin(),a.id.end(),1);
        std::fill(a.val.begin(),a.val.end(),1.f);
        a.val[k]=fp(u);
        unsigned init=_mm_getcsr();
        _mm_setcsr(init&~63u); b.merge(a,8,k,k,k==16,-1); unsigned x=_mm_getcsr();
        _mm_setcsr(init&~63u); c.merge(a,8,k,k,k==16,1); unsigned y=_mm_getcsr();
        _mm_setcsr(init);
        CHECK(c.same(b,0,k));
        printf("dead-only row=1 depth=1 width=%u raw=%08x v8_flags=%x y21_flags=%x\n",k,u,x&63,y&63);
    }
}
