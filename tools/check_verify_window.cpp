#include "../native-v2/engine/src/program/wizza_verify_window.hpp"
#include <cassert>
#include <cstdio>
#include <limits>
int main() {
    wizza::VerifyWindow w;
    float q[7]={.8f,.8f,.8f,.8f,.8f,.8f,.8f};
    int count=0;
    for(int cap=2;cap<=8;++cap) for(int base=1;base<=cap;++base) {
        for(int rep=0;rep<256;++rep) {
            for (int j=0;j<7;++j) q[j]=float((j*37+rep*7)%101)/100;
            int n=w.select(cap,base,q);
            assert(n>=1 && n<=cap && n>=base-1 && n<=base+2);
            int a=rep%n;
            w.observe(n,a,9.0+1.4*n);
            assert(w.slope>=.055 && w.slope<=.20);
            ++count;
        }
    }
    wizza::VerifyWindow x;
    for(float &p:q)p=.9f;
    x.select(8,5,q);
    x.observe(6,1,12);
    assert(x.data[0][7].hits==1 && x.data[1][7].hits==0 && x.data[1][7].total==1);
    for(int i=2;i<7;++i) assert(x.data[i][7].total==0);
    q[0]=std::numeric_limits<float>::quiet_NaN();
    assert(x.select(8,4,q)==4);
    x.observe(4,3,13);
    assert(x.rounds==1);
    assert(x.select(9,6,q)==6 && x.select(8,3,nullptr)==3);
    wizza::VerifyWindow hot, cold;
    for(float &p:q)p=.7f;
    for(int i=0;i<120;++i) {
        int a=hot.select(8,5,q), b=cold.select(8,5,q);
        hot.observe(a,a-1,14); cold.observe(b,0,14);
    }
    assert(hot.select(8,5,q)>cold.select(8,5,q));
    std::printf("%d bounded choices, censored rejection and calibration passed\n",count);
}
