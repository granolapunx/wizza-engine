// Standalone CPU correctness test. Does not load a model or require CUDA.
#include "../native-v2/engine/src/core/hypercore_v3.hpp"
#include <cassert>
#include <random>
#include <cstdio>
int main() {
    std::mt19937 rng(42);
    int32_t ids[256]{}, resident[512]{};
    int64_t first[256]{};
    wizza::v3::Union<256> links;
    for(int range: {1,32,64,128,256,512}) {
        for(int n=1;n<=256;++n) {
            for(int i=0;i<n;++i) ids[i]=int(rng()%(range+1))-1;
            assert(links.build(ids,n,range,first));
            int total=0;
            for(int i=0;i<n;++i) {
                const int head=int(std::find(ids,ids+i,ids[i])-ids);
                assert(first[i]==head);
                if(head!=i) continue;
                int row=i;
                for(int j=i;j<n;++j) if(ids[j]==ids[i]) {
                    assert(j==row);
                    row=links.next[row];
                    ++total;
                }
                assert(row==n);
            }
            assert(total==n);
        }
    }
    assert(!links.build(ids,257,256,first));
    assert(!links.build(ids,5,513,first));
    ids[0]=-2;
    assert(!links.build(ids,5,512,first));
    ids[0]=512;
    assert(!links.build(ids,5,512,first));
    wizza::v3::Transition t;
    int out[2]{};
    ids[0]=14; ids[1]=77; resident[77]=-1;
    for(int i=0;i<10;++i) {
        int n=t.propose(3,resident,256,out,0,2);
        if(i>=3) assert(n==1 && out[0]==77);
        t.observe(ids,2,resident,256);
    }
    assert(t.hits==7 && t.issued==7);
    assert(t.propose(3,resident,256,out,0,0)==0);
    assert(t.propose(67,resident,256,out,0,2)==0);
    resident[77]=9;
    assert(t.propose(3,resident,256,out,0,2)==0);
    std::puts("1536 ordered unions plus transition, capacity and residency guards passed");
}
