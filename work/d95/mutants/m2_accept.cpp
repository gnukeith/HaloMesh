#ifdef NDEBUG
#error "This study requires assertions"
#endif
#include "oracle.hpp"
#include <cfenv>
#include <bit>

Row tail(double u) {
    Row x(V,-80.f);
    x[0]=0;
    fill(x.begin()+split32_offset(V,1),x.begin()+split32_offset(V,2),-38.f);
    double b=1/u-1-0x1p-42;
    for(int i=split32_offset(V,2);i<split32_offset(V,2)+4 && b>0;++i){
        float f=log(b);
        if(exp(double(f))>b) f=nextafterf(f,-INFINITY);
        x[i]=f;
        b-=exp(double(f));
    }
    return x;
}
void witness() {
    for(unsigned seed=1;seed<=32;++seed) {
        Rng rng=verify_rng(seed,3);
        double u=rng.uniform01();
        if(u<.51 || u>.94) continue;
        Row x=tail(u);
        Prob p;
        build_distribution(x.data(),V,1,0,1,p);
        auto gen=verify_rng(seed,3);
        auto d=sample_distribution(p,gen);
        assert(*min_element(p.begin(),p.end())>0);
        int e=split32_offset(V,1),f=split32_offset(V,2);
        double a=accumulate(p.begin(),p.begin()+e,0.);
        double b=accumulate(p.begin()+e,p.begin()+f,0.);
        double z=a+b+accumulate(p.begin()+f,p.end(),0.);
        double cut=u*z;
        cout<<"tail seed="<<seed<<" u="<<hexfloat<<u<<" dense_cut="<<u*accumulate(p.begin(),p.end(),0.)
            <<" A="<<a<<" B="<<b<<" grouped_cut="<<cut<<" A+B="<<a+b<<defaultfloat<<" dense="<<d<<endl;
        assert(d==0 && a<=cut && cut<a+b);
        return;
    }
    abort();
}

constexpr int block=256;
struct Box { double lo,hi; };
constexpr double g=0x1p-36;
Box around(double s,double error) {
    return {max(0.,nextafter(s-error,-INFINITY)), nextafter(s+error,INFINITY)};
}
int edge(int r,int n){
    if(r==3) return n;
    return n==V?split32_offset(V,r):r*n/3;
}
struct Stats {
    long equal=0,extra=0;
    long acc=0,accFix=0,repair=0,zero=0,probes=0,steps=0,rows=0,early=0;
    long tries[3]{},miss[3]{};
    void print(const char* name) const {
        cout<<name<<" rows="<<rows<<" sameMax="<<equal<<" extraExp="<<extra<<" acceptChecks/repairs="<<acc<<"/"<<accFix
            <<" normalizersReplayed="<<repair<<" noDraw="<<zero<<" lowZ="<<early
            <<" blockProbes="<<probes<<" inBlockAdds="<<steps<<" Q/bonus/residual tries:misses";
        for(int k=0;k<3;k++) cout<<" "<<tries[k]<<":"<<miss[k];
        cout<<endl;
    }
} stat;
struct Index {
    int off[4]={};
    array<Prob,3> ends;
    double before[4]={};
    template<class Weight> Index(int n,Weight weight) {
        assert(n>=3 && n<=V);
        for(int r=1;r<=3;r++) off[r]=edge(r,n);
        for(int r=0;r<3;++r){
            double s=0;
            ends[r].reserve((off[r+1]-off[r]+block-1)/block);
            for(int i=off[r];i<off[r+1];++i){
                s+=weight(i);
                if((i-off[r]+1)%block==0 || i+1==off[r+1]) ends[r].push_back(s);
            }
            before[r+1]=before[r]+s;
        }
    }
    double sum() const {return before[3];}
    template<class Weight> int candidate(double u,Weight weight,bool residual) const {
        double scale=residual?1.:1./sum();
        double target=residual?u*sum():u;
        int r=0;
        while(r<3 && before[r+1]*scale<=target) ++r;
        if(r==3) return -1;
        auto prefix=[&](double x){return (before[r]+x)*scale;};
        auto &v=ends[r];
        auto it=upper_bound(v.begin(),v.end(),target,[&](double t,double x){
            ++stat.probes;
            return t<prefix(x);
        });
        if(it==v.end()) return -1;
        int start=off[r]+int(it-v.begin())*block;
        double s=it==v.begin()?0.:it[-1];
        for(int i=start;i<min(start+block,off[r+1]);++i){
            double prev=s;
            s+=weight(i);
            ++stat.steps;
            if(target>=prefix(s)) continue;
            double err=(residual?32:16)*g;
            Box cut=around(target,err);
            return around(prefix(prev),err).hi<=cut.lo && cut.hi<around(prefix(s),err).lo ? i:-1;
        }
        return -1;
    }
};
struct Weights {
    Prob w;
    Index idx;
    double inv;
    Weights(const float* x,int n,float temp):w(n),idx(build(x,n,temp),[&](int i){return w[i];}),inv(1./idx.sum()){}
    int build(const float* x,int n,float temp){
        assert(n>=3 && n<=V && isfinite(temp) && temp>0);
        double a=1./double(max(temp,1e-5f)),m=-INFINITY;
        double local[3];
        for(int r=0;r<3;++r){
            local[r]=-INFINITY;
            int end=edge(r+1,n);
            for(int i=edge(r,n);i<end;++i){
                assert(isfinite(x[i]));
                local[r]=max(local[r],double(x[i])*a);
            }
            m=max(m,local[r]);
        }
        // Also run a separate control that speculates each rank owns the global max.
        bool one=false,unanimous=true;
        for(int r=0;r<3;++r){
            bool reuse=bit_cast<uint64_t>(local[r])==bit_cast<uint64_t>(m);
            unanimous&=reuse;
            int end=edge(r+1,n);
            for(int i=edge(r,n);i<end;++i){
                double early=exp(double(x[i])*a-local[r]);
                w[i]=exp(double(x[i])*a-m);
                if(reuse) assert(bit_cast<uint64_t>(early)==bit_cast<uint64_t>(w[i]));
                else {assert(isfinite(early));++stat.extra;}
                assert(w[i]>=0 && w[i]<=1);
                if(double(x[i])*a==m) assert(w[i]==1);
                one|=w[i]==1;
            }
        }
        stat.equal+=unanimous;
        assert(one);
        ++stat.rows;
        return n;
    }
    Box at(int i)const{
        double t=idx.sum();
        Box z=around(t,4*g*t);
        return {w[i]*(1./z.hi),w[i]*(1./max(z.lo,w[i]))};
    }
    double exact()const{
        ++stat.repair;
        return 1./accumulate(w.begin()+idx.off[1],w.end(),idx.before[1]);
    }
};
template<class Weight> int replay(int n,Weight weight,Rng& rng,bool drawn,double u){
    double z=0;
    for(int i=0;i<n;i++) z+=weight(i);
    if(!(z>0 && isfinite(z))){
        assert(!drawn);
        ++stat.zero;
        return -1;
    }
    double target=(drawn?u:rng.uniform01())*z;
    int last=-1;
    double s=0;
    for(int i=0;i<n;i++){
        double x=weight(i);
        if(x>0) last=i;
        s+=x;
        if(s>target) return i;
    }
    return last;
}
int draw(const Weights& p,Rng& rng,int kind){
    ++stat.tries[kind];
    double u=rng.uniform01();
    int d=p.idx.candidate(u,[&](int i){return p.w[i];},false);
    if(d>=0) return d;
    ++stat.miss[kind];
    double a=p.exact();
    return replay(p.w.size(),[&](int i){return p.w[i]*a;},rng,true,u);
}
struct Decision { int token; bool accepted; };
Decision verify(const Weights& p,const Weights& q,unsigned d,Rng& rng){
    if(d>=q.w.size()) return {-1,false};
    ++stat.acc;
    Box a=p.at(d),b=q.at(d);
    bool valid=b.lo>0 && b.hi<=1;
    double u=valid?rng.uniform01():0;
    if(valid && u*b.hi<a.lo+1e-9) return {int(d),true};
    auto residual=[&](int i,double x,double y){return max(0.,p.w[i]*x-q.w[i]*y);};
    int n=p.w.size();
    bool drawn=false;
    double v=0;
    if(valid && u*b.lo>=a.hi){
        ++stat.tries[2];
        auto w=[&](int i){return residual(i,p.inv,q.inv);};
        Index idx(n,w);
        if(around(idx.sum(),32*g).lo>0){
            v=rng.uniform01();
            drawn=true;
            int hit=idx.candidate(v,w,true);
            if(hit>=0) return {hit,false};
        } else ++stat.early;
        ++stat.miss[2];
    } else ++stat.accFix;
    double x=p.exact(),y=q.exact();
    double qd=q.w[d]*y;
    if(!(qd>0 && qd<=1)) return {-1,false};
    if(!valid) u=rng.uniform01();
    if(u*qd<p.w[d]*x){
        assert(!drawn);
        return {int(d),true};
    }
    return {replay(n,[&](int i){return residual(i,x,y);},rng,drawn,v),false};
}

Decision refrow(const Row& batch,const Tokens& drafts,Seq* s,const Params& sp,int64_t kVocab,unsigned j){
    struct {uint64_t step_id=2;} plan;
    const uint32_t count=4,r0=0;
    Prob p_probs,residual(kVocab);
    #include "verify.inc"
    uint32_t t=0;
    bool accepted=false;
    auto status=verify_one_row(j,t,accepted);
    assert(status==HM_ENGINE_OK || status==HM_ENGINE_E_PROTOCOL);
    return {status==HM_ENGINE_OK?int(t):-1,accepted};
}
long prefixChecks=0;
void audit(const Weights& p,const Prob& exact,const Weights* q=nullptr,const Prob* qp=nullptr){
    double sum=0,local=0,base=0;
    for(int r=0;r<3;r++){
        local=0;
        for(int i=p.idx.off[r];i<p.idx.off[r+1];i++){
            auto t=p.at(i);
            assert(t.lo<=exact[i] && exact[i]<=t.hi);
            sum+=q?max(0.,exact[i]-qp->at(i)):exact[i];
            local+=q?max(0.,p.w[i]*p.inv-q->w[i]*q->inv):p.w[i];
            Box b=around((base+local)*(q?1.:p.inv),(q?32:16)*g);
            assert(b.lo<=sum && sum<=b.hi);
            ++prefixChecks;
        }
        base+=local;
    }
    if(!q) assert(around(1,16*g).lo<=sum && sum<=around(1,16*g).hi);
}
long cycles=0,errors=0,stops[5]{},eagerRows=0,drawCount=0;
void cycle(const Row& q,const Row& p,Params dp,Params sp,unsigned cap=4,int forced=-1){
    int n=q.size()/3;
    assert(3*n==int(q.size()) && 4*n==int(p.size()));
    Seq s;
    Tokens drafts;
    vector<Weights> kept;
    vector<Prob> truth;
    for(unsigned r=0;r<3;++r){
        const float* a=q.data()+r*n;
        Prob z;
        build_distribution(a,n,dp.temperature,0,1,z);
        s.pending_q_probs.insert(s.pending_q_probs.end(),z.begin(),z.end());
        draws.clear();
        auto d=draft::reference(dp,s,r,z);
        auto trace=draws;
        draws.clear();
        Rng rng(draft::mix64(dp.seed^phi^(uint64_t(1)<<32)^(1131u+r)));
        kept.emplace_back(a,n,dp.temperature);
        audit(kept.back(),z);
        assert(draw(kept.back(),rng,0)==int(d) && trace==draws && trace.size()==1);
        drawCount+=trace.size();
        drafts.push_back(d);
        truth.push_back(z);
    }
    if(forced>=0) drafts[0]=forced;
    Tokens ref,got;
    draws.clear();
    auto status=reference(p,drafts,&s,sp,ref,cap,n);
    auto trace=draws;
    vector<uint64_t> taken;
    bool done=false,error=false;
    for(unsigned r=0;r<cap;++r){
        draws.clear();
        auto expected=refrow(p,drafts,&s,sp,n,r);
        auto rowTrace=draws;
        draws.clear();
        auto rng=verify_rng(sp.seed,r);
        Weights w(p.data()+r*n,n,sp.temperature);
        auto result=r<3?verify(w,kept[r],drafts[r],rng):Decision{draw(w,rng,1),false};
        assert(expected.token==result.token && expected.accepted==result.accepted && rowTrace==draws);
        assert(rowTrace.empty() || rng.state==rowTrace.back()+phi);
        drawCount+=draws.size();
        ++eagerRows;
        Prob exact;
        build_distribution(p.data()+r*n,n,sp.temperature,0,1,exact);
        audit(w,exact);
        if(r<3) audit(w,exact,&kept[r],&truth[r]);
        if(done) continue;
        taken.insert(taken.end(),draws.begin(),draws.end());
        if(result.token<0) {error=done=true;continue;}
        got.push_back(result.token);
        if(!result.accepted){++stops[r];done=true;}
        else if((sp.eos_token_id && sp.eos_token_id==got.back()) || r+1==cap){++stops[4];done=true;}
    }
    assert(done && status==(error?HM_ENGINE_E_PROTOCOL:HM_ENGINE_OK));
    assert(trace==taken && ref==got && spec_valid_rows(4,ref.size())==spec_valid_rows(4,got.size()));
    errors+=error;
    ++cycles;
}
Row copies(Row x,int k){
    Row a;
    for(int i=0;i<k;i++) a.insert(a.end(),x.begin(),x.end());
    return a;
}
void stress(){
    witness();
    auto rng=verify_rng(1,3),temp=rng;
    auto row=tail(temp.uniform01());
    assert(draw(Weights(row.data(),V,1),rng,1)==0 && rng.state==temp.state && stat.miss[1]==1);
    Row peak(V,-80.f);
    peak[0]=0;
    Row y=copies(peak,3);
    y.insert(y.end(),row.begin(),row.end());
    cycle(copies(peak,3),y,{1,1},{1,1});
    auto s=verify_rng(1,0);
    double u=s.uniform01();
    assert(u>.5);
    Row close=tail(u);
    cycle(copies(peak,3),copies(close,4),{1,1},{1,1});
    assert(stat.accFix>0);
    Row zeros(V,-1000.f);
    zeros[0]=0;
    Row tiny=zeros;
    tiny[1]=-745;
    assert(exp(-745.)==numeric_limits<double>::denorm_min());
    cycle(copies(tiny,3),copies(tiny,4),{1,1},{1,1},4,1);
    assert(stat.zero==1);
    Row shift=zeros;
    shift[V-1]=-745;
    cycle(copies(tiny,3),copies(shift,4),{1,1},{1,1},4,1);
    cycle(copies(zeros,3),copies(shift,4),{1,1},{1,1},4,1);
    cycle(copies(zeros,3),copies(shift,4),{1,1},{1,1},4,V);
    assert(errors==3 && stat.early>=2);
    auto resRng=verify_rng(1,0);
    resRng.uniform01();
    double rv=resRng.uniform01();
    cout<<"subnormal u2="<<hexfloat<<rv<<defaultfloat<<" rounded_to_total="<<(rv*exp(-745.)==exp(-745.))<<endl;
    assert(rv*exp(-745.)==exp(-745.));
    Row last(V,-80.f);
    last.back()=0;
    long before=stat.miss[2];
    cycle(copies(last,3),copies(tail(rv),4),{1,1},{1,1});
    assert(stat.miss[2]>before);
    for(unsigned seed=0;seed<32;seed++){
        Rng dr(draft::mix64(seed^phi^(uint64_t(1)<<32)^1131u));
        double v=dr.uniform01();
        if(v<.51 || v>.94) continue;
        cout<<"draft boundary seed="<<seed<<endl;
        auto z=tail(v);
        cycle(copies(z,3),copies(z,4),{seed,1},{seed,1});
        break;
    }
    assert(stat.miss[0] && stat.miss[1] && stat.miss[2]);
    stat.print("stress");
    stat={};
}
int main(){
    static_assert(numeric_limits<double>::is_iec559 && numeric_limits<double>::digits==53);
    assert(fegetround()==FE_TONEAREST);
    stress();
    vector<Row> small;
    for(float a:{-1000.f,-745.f,-37.f,0.f}) for(float b:{-1000.f,-745.f,-37.f,0.f})
        for(float c:{-1000.f,-745.f,-37.f,0.f}) small.push_back({a,b,c});
    for(auto& q:small) for(auto& p:small) for(uint64_t seed:{0,1,79}){
        cycle(copies(q,3),copies(p,4),{seed,1},{seed,1});
        cycle(copies(q,3),copies(p,4),{seed,.7f},{seed,1e-8f,2},2);
    }
    stat.print("small");
    stat={};
    mt19937 random(79);
    for(unsigned k=0;k<24;++k){
        Row q(3*V),p(4*V);
        float temp=k%3==0?.7f:(k%3==1?1.f:1e-8f);
        for(auto& x:q) x=float(int(random()%65537)-32768)/4096;
        for(auto& x:p) x=float(int(random()%65537)-32768)/4096;
        copy_n(q.begin(),(k%4)*V,p.begin());
        cycle(q,p,{k,temp},{k,temp});
    }
    stat.print("full_random");
    cout<<"speculative max extra fraction="<<double(stat.extra)/(stat.rows*V)<<endl;
    stat={};
    for(unsigned k=0;k<8;k++) cycle(Row(3*V),Row(4*V),{k,.3f},{k,1.1f});
    stat.print("full_flat");
    assert(cycles==errors+accumulate(stops,stops+5,0L));
    cout<<"cycles="<<cycles<<" errors="<<errors<<" eager_verify_rows="<<eagerRows
        <<" draws_including_drafts="<<drawCount<<" audited_prefixes="<<prefixChecks
        <<" stops rejection0/1/2/bonus/EOS-cap=";
    for(long n:stops){assert(n>0);cout<<n<<" ";}
    cout<<endl;
}
