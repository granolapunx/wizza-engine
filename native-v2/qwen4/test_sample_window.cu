#include "qwen4_sampling.cuh"
#include "../runtime/src/spec/rejection_sampler.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
using namespace wizza::qwen4;
#define CHECK(x) do { if((x)!=cudaSuccess) return __LINE__; } while(0)
int main() {
    std::mt19937 rng(42);
    int *d_ids,*answer;
    float *d_vals;
    CHECK(cudaMalloc(&d_ids,512*sizeof(int)));
    CHECK(cudaMalloc(&d_vals,512*sizeof(float)));
    CHECK(cudaMalloc(&answer,2*sizeof(int)));
    int tests=0;
    for(int k:{1,2,16,20,64}) for(int n=1;n<=7;n++) for(int rep=0;rep<48;rep++) {
        SampleWindow s{};
        s.n=n; s.cols=rep%2?16:0; s.temperature=.6f;
        s.top_p=rep%3?.95f:1.f; s.min_p=rep%5?.0f:.07f;
        int ids[512]={},prefix=-1,token=-1;
        float vals[512]={};
        for(int i=0;i<=n;i++) {
            float p[64]={},z=0;
            for(int j=0;j<k;j++) {
                ids[i*k+j]=j;
                float v=rep%11==0?0.f:float(int(rng()%10000)-5000)*.001f;
                vals[i*k+j]=v;
            }
            auto *v=vals+i*k;
            std::sort(v,v+k,std::greater<float>());
            for(int j=0;j<k;j++) {p[j]=std::exp(v[j]/s.temperature-v[0]/s.temperature); z+=p[j];}
            float floor=(p[0]/z)*s.min_p, mass=0;
            for(int j=0;j<k;j++) {
                p[j]/=z;
                if(p[j]<floor) p[j]=0;
                mass+=p[j];
                if(j && s.top_p<1 && mass>s.top_p) p[j]=0;
            }
            int proposed=-1,cols=i<n?s.cols:0;
            if(i<n) {
                if(cols) {
                    float draft[16];
                    for(int j=0;j<cols;j++) {
                        s.ids[i][j]=int(rng()%(k+1));
                        draft[j]=float(rng()%100)*.01f;
                    }
                    if(!wz::spec::draft(s.ids[i],draft,cols,s.temperature,
                            wz::spec::Philox(42,tests,i,0).u(),s.q[i],proposed)) return 1;
                } else proposed=rep%4 ? int(rng()%k) : 0;
                s.proposed[i]=proposed;
            }
            s.accept[i]=wz::spec::Philox(42,tests,i,1).u();
            s.draw[i]=wz::spec::Philox(42,tests,i,i<n?2:3).u();
            if(prefix<0) {
                int rc=wz::spec::decide(ids+i*k,p,k,proposed,cols?s.ids[i]:nullptr,cols?s.q[i]:nullptr,cols,
                                        s.accept[i],s.draw[i],token);
                if(rc<0) return 2;
                if(!rc) prefix=i;
            }
        }
        CHECK(cudaMemcpy(d_ids,ids,sizeof(ids),cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_vals,vals,sizeof(vals),cudaMemcpyHostToDevice));
        decide_window<<<1,256>>>(s,k,d_ids,d_vals,answer);
        int got[2];
        CHECK(cudaMemcpy(got,answer,sizeof(got),cudaMemcpyDeviceToHost));
        if(got[0]!=prefix || got[1]!=token) {
            printf("case %d K=%d n=%d got %d %d expected %d %d\n",tests,k,n,got[0],got[1],prefix,token);
            return 3;
        }
        ++tests;
    }
    printf("GPU vs scalar Philox acceptance and residual %d/%d\n",tests,tests);
    cudaFree(d_ids);cudaFree(d_vals);cudaFree(answer);
}
