// Exercise the same row dispatcher used by CPU workers, with every batch width.
// Build with WIZZA_HAVE_VNNI_TU=1 and link the Qwen VNNI translation unit.
#include "qwen4_cpu_vnni.hpp"
#include <vector>
#include <random>
#include <cstdint>
#include <cstdio>
#include <cstring>
namespace wizza { namespace qwen4 {
struct alignas(32) CpuQAct32 {
    int8_t  qs[32];
    float   scale;
    int32_t sum0;
    int32_t sum1;
    int32_t sum_all;
};
}}
using namespace wizza::qwen4;
int main(){
    if (!cpu_has_avx512_vnni()) {
        std::puts("SKIP AVX512 VNNI unavailable");
        return 77;
    }
    std::mt19937 generator(739514);
    unsigned comparisons=0;
    for (int type : {16,22,23}) {
        const unsigned block=type==16 ? 66 : type==22 ? 82 : 136;
        for (int k : {256,2048,2560}) {
            size_t stride=size_t(k/256)*block;
            std::vector<uint8_t> buf(4*stride+3);
            std::vector<CpuQAct32> a(8*k/32);
            const CpuQAct32 *rows[8];
            for (int c=0;c<8;++c) rows[c]=a.data()+c*k/32;
            for (int trial=0;trial<64;++trial) {
                auto w=buf.data()+3;
                for (auto &u:buf) u=uint8_t(generator());
                for (size_t offset=0;offset<4*stride;offset+=block)
                    w[offset+1]=uint8_t(16+generator()%16);
                for (auto &x:a) {
                    for (auto &val:x.qs) val=int(generator()%255)-127;
                    x.scale=(1+generator()%200)*.0001f;
                }
                for (int c=1;c<=8;++c) {
                    float plain[4][8]{},fast[4][8]{};
                    if (!vnni_dot_4rows(type,w,stride,k,rows,c,plain,0) ||
                        !vnni_dot_4rows(type,w,stride,k,rows,c,fast,7) ||
                        std::memcmp(plain,fast,sizeof(plain))) {
                        std::fprintf(stderr,"IQ mismatch type=%d K=%d C=%d trial=%d\n",type,k,c,trial);
                        return 1;
                    }
                    ++comparisons;
                }
            }
        }
    }
    std::printf("PASS %u comparisons, widths 1..8, IQ4_XS vector, IQ2 PDEP %s\n",
        comparisons,cpu_iq_deposit()?"enabled":"unavailable");
}
