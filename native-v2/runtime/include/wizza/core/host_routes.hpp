#pragma once
#include <cstdint>
namespace wizza::core {
// Map at most sixteen tokens x sixteen experts. Only CPU routes and
// explicit zero rows require host stores in a device-owned window.
struct HostRoutes {
    struct Row { uint8_t entry, token; };
    Row pending[256];
    uint32_t tokens=0;
    int count=0, hits=0;
    bool zeros=false;

    void collect(const int32_t* kind,int rows,int k) noexcept {
        count=hits=0;
        tokens=0;
        zeros=false;
        for (int t=0,i=0;t<rows;++t) {
            uint32_t mask=0;
            for (int j=0;j<k;++j,++i) {
                if (kind[i]==0) { ++hits; continue; }
                pending[count++]={uint8_t(i),uint8_t(t)};
                mask|=uint32_t(kind[i]==-1);
                zeros|=kind[i]==-2;
            }
            tokens|=mask<<t;
        }
    }
};
}
