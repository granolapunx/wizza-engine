#include "../src/memory/index_loan.hpp"
#include <cassert>
#include <cstdio>
#include <functional>
#include <map>
#include <set>
using namespace wizza::core_v3;
int main() {
    assert(index_tail(10,262144,0,256,1024,100).empty());
    assert(index_tail(10,262144,4,256,1025,100).empty());
    assert(index_tail(10,2048,4,256,1024,100).empty());
    assert(index_tail(10,262144,4,128,1024,100).empty());
    assert(index_tail(SIZE_MAX,262144,4,256,1024,100).empty());
    int cases=0;
    for(int ctx:{2048,8192,32768,65536,131072,262144,1048576})
    for(size_t bytes:{256,512})
    for(size_t slot:{1280<<10,1664<<10,2112<<10,4112<<10})
    for(size_t count:{0,1,17,103,1000}){
        const size_t layer=ctx/4*bytes;
        auto list=index_tail(12,ctx,4,bytes,slot,count);
        assert(list.size()<=count);
        std::set<size_t> offsets;
        int last=ctx;
        for(auto x:list) {
            assert(x.offset%256==0 && x.safe<=last && x.safe>=2048);
            assert(x.offset/layer<12 && x.offset%layer+slot<=layer);
            assert(x.offset%layer>=size_t(x.safe/4+256)*bytes);
            assert(offsets.insert(x.offset).second);
            last=x.safe;
        }
        size_t prev=0;
        for(auto x:offsets){ assert(x>=prev); prev=x+slot; }
        ++cases;
    }
    uint8_t data[16]={};
    std::vector<uint8_t*> ptr;
    for(int i=0;i<8;i++) ptr.push_back(data+i);
    std::vector<int> life={100,100,80,20,95,90,45,30}, original=life;
    const std::vector<size_t> cap={4,2,2,2,2,4,2,4};
    order_index_loans(2,2,ptr,cap,life);
    std::set<int> ids;
    for(int i=0;i<8;i++){
        int j=int(ptr[i]-data);
        assert(ids.insert(j).second && cap[i]==cap[j] && life[i]<=original[j]);
        if(i<2) assert(i==j);
        if(i) assert(life[i]<=life[i-1]);
    }
    size_t active=ptr.size();
    for(int n:{0,20,21,70,100,0,95,96,3,100}){
        while(active>2 && life[active-1]<n) --active;
        while(active<life.size() && life[active]>=n) ++active;
        for(size_t i=0;i<life.size();i++){
            assert((i<active)==(n<=life[i]));
            if(i<active) assert(n<=original[ptr[i]-data]);
        }
    }
    std::printf("PASS %d geometries, boundaries, size classes, reclaim/restore\n",cases);
}
