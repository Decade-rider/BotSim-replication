// Batched implementation of the default BotSim tick. Mesa supplies the graph,
// activation order, initial states and live NumPy random stream.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <vector>

using Draw = double (*)(void*);
using Bits = std::vector<uint64_t>;

static bool insert(Bits& bits, unsigned id) {
    auto& word = bits[id >> 6];
    uint64_t mask = uint64_t(1) << (id & 63);
    bool fresh = !(word & mask);
    word |= mask;
    return fresh;
}

static int prune(Bits& bits, unsigned cutoff) {
    int removed = 0;
    unsigned w = cutoff >> 6;
    for (unsigned j = 0; j < w; ++j) {
        removed += std::popcount(bits[j]);
        bits[j] = 0;
    }
    uint64_t old = bits[w] & ((uint64_t(1) << (cutoff & 63)) - 1);
    removed += std::popcount(old);
    bits[w] ^= old;
    return removed;
}

// kind = human, bad bot, correction bot, good bot (0..3).
extern "C" __declspec(dllexport) int simulate_correction_only(int n, int nh, const int* kind,
    const int* offsets, const int* nbrs, int limit, int threshold,
    double pg, double pc, double pp, void* rng, Draw draw, int* trace) {
    try {
        std::vector<int> bad(n), goodCount(n), badCount(n), seenCount(n);
        for (int i=0;i<n;++i) bad[i] = kind[i]==1;
        unsigned nextId = 0;
        std::vector<unsigned> generation(limit+1);
        std::vector<std::vector<unsigned>> inbox(n), next(n), generated(n);
        const size_t words = (size_t(2)*n*limit)/64 + 1;
        std::vector<Bits> seen(n, Bits(words)), held(n, Bits(words));
        for (int tick=1;tick<=limit;++tick) {
            generation[tick] = nextId;
            for (int i=0;i<n;++i) {
                generated[i].clear();
                if (draw(rng) < pg && kind[i] != 2) {
                    int count=kind[i] ? 2 : 1;
                    for (int j=0;j<count;++j)
                        generated[i].push_back(2*nextId++ + bad[i]);
                }
            }
            for (int i=0;i<n;++i) {
                if (kind[i]==0) {
                    for (auto msg: inbox[i])
                        if (draw(rng)<pc) ((msg&1) ? badCount[i] : goodCount[i])++;
                } else if (kind[i]==1) {
                    for (auto& msg:inbox[i]) msg |= 1u;
                } else if (kind[i]==2) {
                    for (auto& msg:inbox[i]) msg &= ~1u;
                }
                next[i].clear();
                std::fill_n(held[i].begin(), (nextId+63)/64, uint64_t(0));
            }
            for (int i=0;i<n;++i) {
                if (tick>15 && seenCount[i]>2000)
                    seenCount[i] -= prune(seen[i], generation[tick-15]);
                auto forward = [&](unsigned msg) {
                    unsigned id=msg>>1;
                    if (!insert(seen[i],id)) return;
                    ++seenCount[i];
                    bool msgBad=msg&1;
                    if ((bad[i] && !msgBad) || (kind[i]>=2 && msgBad)) return;
                    for (int j=offsets[i];j<offsets[i+1];++j) {
                        int dest=nbrs[j];
                        if (draw(rng)<pp && insert(held[dest],id))
                            next[dest].push_back(msg);
                    }
                };
                for (auto msg:inbox[i]) forward(msg);
                for (auto msg:generated[i]) forward(msg);
            }
            inbox.swap(next);
            int totalBad=0;
            for (int i=0;i<n;++i) if (kind[i]==0) {
                if ((bad[i] ? goodCount[i] : badCount[i])>=threshold) {
                    bad[i]=1-bad[i];
                    goodCount[i]=badCount[i]=0;
                }
                totalBad+=bad[i];
            }
            trace[tick-1]=totalBad;
            if (totalBad==nh) return tick;
        }
        return limit;
    } catch (...) {return -1;}
}
