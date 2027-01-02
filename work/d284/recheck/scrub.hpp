static bool fail_new;
extern "C" void* __real__Znwm(size_t);
extern "C" void* __wrap__Znwm(size_t n) {
    if(fail_new && n==24576){fail_new=false;throw std::bad_alloc();}
    return __real__Znwm(n);
}
static void scrub() {
    constexpr unsigned k=1024,rows=3;
    Planes a(3*rows*k),b(rows*k);
    for(size_t i=0;i<a.id.size();i++){a.id[i]=i;a.val[i]=1.f;}
    auto clear=[](){std::fill_n(wipes,5,0);};
    clear();b.merge(a,rows,k,k,false,8);
    CHECK(wipes[0]==1 && wipes[4]==1);
    for(unsigned rk=0;rk<3;++rk) for(unsigned j=0;j<k;++j) a.id[(rk*rows+1)*k+j]=UINT32_MAX;
    clear();b.merge(a,rows,k,k,false,8);
    CHECK(wipes[0]==2 && wipes[4]==2);
    clear();b.merge(a,rows,k,k,true,8);
    CHECK(wipes[1]==2 && wipes[2]==2 && wipes[4]==4);
    a.id[2*k+5]=0x80000001;
    clear();b.merge(a,rows,k,k,true,8);
    CHECK(wipes[1]==3 && wipes[2]==2 && wipes[4]==5);
    clear();fail_new=true;
    bool thrown=false;
    try{ b.merge(a,rows,k,k,true,8); }
    catch(const std::bad_alloc &){thrown=true;}
    CHECK(thrown && !fail_new && wipes[1]==2 && wipes[2]==2 && wipes[4]==4);
    clear();b.merge(a,rows,k,k,true,8);
    CHECK(wipes[1]==3 && wipes[2]==2 && wipes[4]==5);
    clear();b.merge(a,rows,k,k,false,1);
    CHECK(wipes[0]==1 && wipes[4]==1);
    puts("PASS verified bzero bytes on fast completion, exceptional resume, generic shrink, high-ID, bad_alloc unwind and reuse");
}
