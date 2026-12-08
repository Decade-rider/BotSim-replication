// CPU-parallel version of the Mesa-compatible tick loop. The serial NumPy
// PCG64 draw order is partitioned by the exact draw count of each agent.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cmath>
#include <intrin.h>
#include <omp.h>
#include <vector>

struct U128 { uint64_t lo, hi; };
struct Step { U128 mul, add; };

static inline U128 times(U128 a,U128 b) {
    uint64_t upper;
    uint64_t lower = _umul128(a.lo,b.lo,&upper);
    return {lower, upper+a.lo*b.hi+a.hi*b.lo};
}
static inline U128 plus(U128 a,U128 b) {
    uint64_t lower=a.lo+b.lo;
    return {lower,a.hi+b.hi+(lower<a.lo)};
}
static inline U128 advance(U128 a,const Step& step) {
    return plus(times(a,step.mul),step.add);
}
static inline uint64_t output(U128 a) {
    return _rotr64(a.hi^a.lo,static_cast<int>(a.hi>>58));
}
static inline double uniform(U128 a) {
    return static_cast<double>(output(a)>>11) * 0x1.0p-53;
}
struct Generator {
    Step powers[64];
    explicit Generator(U128 inc) {
        powers[0]={{0x4385df649fccf645ULL,0x2360ed051fc65da4ULL},inc};
        for(unsigned j=1;j<64;++j) {
            Step prev=powers[j-1];
            powers[j]={times(prev.mul,prev.mul),advance(prev.add,prev)};
        }
    }
    U128 jump(U128 x,uint64_t n) const {
        for(unsigned j=0;n;n>>=1,++j) if(n&1) x=advance(x,powers[j]);
        return x;
    }
    Step stride(unsigned n) const {
        U128 add=jump({0,0},n), mul={1,0};
        for(unsigned j=0;n;n>>=1,++j) if(n&1) mul=times(mul,powers[j].mul);
        return {mul,add};
    }
};

struct Incoming { int source, port; };
using Bits=std::vector<uint64_t>;

// NumPy forms its double from the top 53 bits. Compare those same bits
// directly; ceil also handles a probability between two representable draws.
static uint64_t probability_limit(double p) {
    return static_cast<uint64_t>(std::ceil(std::ldexp(p,53)));
}
static inline bool mark(Bits& bits,unsigned k) {
    auto& w=bits[k>>6];uint64_t mask=1ULL<<(k&63);
    if(w&mask) return false;
    w|=mask; return true;
}
static int prune(Bits& bits,unsigned cutoff) {
    int count=0;unsigned whole=cutoff>>6;
    for(unsigned j=0;j<whole;++j) {
        count+=std::popcount(bits[j]);bits[j]=0;
    }
    auto old=bits[whole]&((1ULL<<(cutoff&63))-1);
    count+=std::popcount(old);bits[whole]^=old;
    return count;
}

// rng words = state.lo, state.hi, inc.lo, inc.hi; leave final state in-place.
extern "C" __declspec(dllexport) int simulate_parallel_correction_only(int n,int nh,const int* kind,
    const int* offsets,const int* nbrs,int limit,int threshold,double pg,double pc,
    double pp,uint64_t* rng,int* trace,int threads) {
    try {
        Generator gen({rng[2],rng[3]}); U128 state={rng[0],rng[1]};
        std::vector<int> bad(n),oppositeCount(n),seenCount(n),generated(n),degree(n);
        std::vector<Step> stride(n),fourSteps(n);
        std::vector<U128> start(n);
        std::vector<std::vector<Incoming>> incoming(n);
        std::vector<std::vector<unsigned>> inbox(n),next(n);
        std::vector<unsigned> birth(limit+1),first(n);
        unsigned nextId=0;
        const unsigned maxId=2*n*limit;
        std::vector<Bits> seen(n,Bits(maxId/64+1));
        std::vector<Bits> held(threads,Bits(maxId/64+1));
        const uint64_t consumeLimit=probability_limit(pc);
        const uint64_t sendLimit=probability_limit(pp);
        for (int s=0;s<n;++s) {
            bad[s]=(kind[s]==1);
            degree[s]=offsets[s+1]-offsets[s];
            stride[s]=gen.stride(degree[s]);
            fourSteps[s]=gen.stride(4*degree[s]);
            for(int e=offsets[s];e<offsets[s+1];++e)
                incoming[nbrs[e]].push_back({s,e-offsets[s]});
        }
        for(int tick=1;tick<=limit;++tick) {
            birth[tick]=nextId;
            for(int i=0;i<n;++i) {
                state=advance(state,gen.powers[0]);
                first[i]=nextId;
                generated[i]=(uniform(state)<pg && kind[i]!=2) ? (kind[i]?2:1) : 0;
                nextId+=generated[i];
            }
            for(int i=0;i<n;++i) if(kind[i]==0) {
                start[i]=state; state=gen.jump(state,inbox[i].size());
            }
            #pragma omp parallel for schedule(dynamic,16) num_threads(threads)
            for(int i=0;i<n;++i) {
                auto& msgs=inbox[i];
                if(kind[i]==0) {
                    U128 local=start[i];
                    // The supported flip rule uses only the opposing tally and
                    // resets both tallies on a flip. The master RNG has already
                    // advanced by the complete inbox length.
                    int needed=threshold-oppositeCount[i];
                    for(auto m:msgs) {
                        local=advance(local,gen.powers[0]);
                        if((m&1)!=static_cast<unsigned>(bad[i]) && (output(local)>>11)<consumeLimit) {
                            if(--needed==0) break;
                        }
                    }
                    oppositeCount[i]=threshold-needed;
                }
                for(int j=0;j<generated[i];++j) msgs.push_back(2*(first[i]+j)+bad[i]);
                if(tick>15 && seenCount[i]>2000) seenCount[i]-=prune(seen[i],birth[tick-15]);
                size_t count=0;
                for(auto m:msgs) {
                    if(!mark(seen[i],m>>1)) continue;
                    ++seenCount[i];
                    if(kind[i]==1) m|=1u;
                    else if(kind[i]==2) m&=~1u;
                    if((bad[i] && !(m&1)) || (kind[i]>=2 && (m&1))) continue;
                    msgs[count++]=m;
                }
                msgs.resize(count);
            }
            for(int i=0;i<n;++i) {
                start[i]=state; state=gen.jump(state,degree[i]*inbox[i].size());
            }
            #pragma omp parallel for schedule(dynamic,8) num_threads(threads)
            for(int dest=0;dest<n;++dest) {
                auto& delivered=next[dest]; delivered.clear();
                auto& bits=held[omp_get_thread_num()];
                std::fill_n(bits.begin(),(nextId+63)/64,uint64_t(0));
                for(auto [s,port]:incoming[dest]) {
                    U128 local=gen.jump(start[s],port+1);
                    Step step=stride[s];
                    const auto& source=inbox[s];
                    auto receive=[&](unsigned m, U128 randomState) {
                        if((output(randomState)>>11)<sendLimit && mark(bits,m>>1))
                            delivered.push_back(m);
                    };
                    // Interleave four independent subsequences of the original
                    // PCG stream. Output messages still follow sender order.
                    size_t j=0;
                    if(source.size()>=4) {
                        U128 r1=advance(local,step),r2=advance(r1,step),r3=advance(r2,step);
                        Step block=fourSteps[s];
                        for(;j+4<=source.size();j+=4) {
                            receive(source[j],local); receive(source[j+1],r1);
                            receive(source[j+2],r2); receive(source[j+3],r3);
                            local=advance(local,block);r1=advance(r1,block);
                            r2=advance(r2,block);r3=advance(r3,block);
                        }
                    }
                    for(;j<source.size();++j) {
                        receive(source[j],local);local=advance(local,step);
                    }
                }
            }
            inbox.swap(next);
            int total=0;
            for(int i=0;i<n;++i) if(kind[i]==0) {
                if(oppositeCount[i]>=threshold) {
                    bad[i]=1-bad[i];oppositeCount[i]=0;
                }
                total+=bad[i];
            }
            trace[tick-1]=total;
            if(total==nh || tick==limit) {rng[0]=state.lo;rng[1]=state.hi;return tick;}
        }
        return -1;
    } catch(...) {return -1;}
}
