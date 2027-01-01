#include "qwen4_cpu_moe.hpp"
#include <cassert>
#include <random>
#include <cstdio>
using namespace wizza::qwen4;
int main(){
    std::mt19937 gen(253);
    float f[8][256];
    CpuQAct32 x[8][8];
    const CpuQAct32 *ap[8];
    const float *fp[8];
    for(int c=0;c<8;c++) {
        for(float &a:f[c]) a=(int(gen()%2001)-1000)/1000.f;
        cpu_quantize_row_32(f[c],x[c],256);
        ap[c]=x[c];fp[c]=f[c];
    }
    for (int ty:{16,17,22}) {
        unsigned char w[82];
        for(int r=0;r<1024;r++){
            for(auto &a:w) a=gen()%256;
            w[0]=0;w[1]=0x30;
            float y[8];
            cpu_dot_row_multi(ty,w,256,ap,fp,8,y);
            for (int c=0;c<8;c++) {
                float q[256];
                for(int j=0;j<256;j++) q[j]=x[c][j/32].qs[j%32]*x[c][j/32].scale;
                float z=wizza::quant::host_dot_row_f32(ty,w,q,256);
                if(fabs(y[c]-z)>1.e-3f*fmaxf(1.f,fabs(z))) {
                    printf("mismatch: %d %d %d %f %f\n",ty,r,c,y[c],z);return 1;
                }
            }
        }
    }
    puts("PASS 24576 AVX2 IQ2_XXS, IQ2_XS, IQ2_S values vs GGUF dequantized reference");
}
