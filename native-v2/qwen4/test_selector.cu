// Standalone check. Supply one or more DF2P Q4 pack paths as arguments.
// This only loads the drafter and synthetic data, no target model.
#include "qwen4_draft.cuh"
#include <cassert>
#include <random>
#include <cmath>
#include <cstdio>
#include <cstdlib>
using namespace wizza::qwen4;
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"%s:%d failed: %s\n",__FILE__,__LINE__,#x); std::abort(); } } while(0)
template <class T> static T* gpu_copy(const T* data, size_t n) {
    T* ptr = nullptr;
    CHECK(cudaMalloc(&ptr,n*sizeof(T)) == cudaSuccess);
    CHECK(cudaMemcpy(ptr,data,n*sizeof(T),cudaMemcpyHostToDevice) == cudaSuccess);
    return ptr;
}

static void selector(const char *pack) {
    DFlash2Drafter draft;
    std::string err;
    CHECK(draft.load(pack,"",err));
    draft.prepare_gpu_selector();
    CHECK(draft.gpu_selector_ready());
    std::mt19937 rng(37);
    draft.h_draft_vocab.resize(2048);
    for (auto& x : draft.h_draft_vocab) x = int(rng() % draft.vocab_size);
    draft.d_draft_vocab = gpu_copy(draft.h_draft_vocab.data(),2048);
    CHECK(!draft.select_device(0, 3, 8, false, nullptr, nullptr, nullptr, 0.f, nullptr));
    int ids[7*64]{}, mapped[7*16]{}, ref[7]{}, gpu[7]{};
    float values[7*64]{}, dense[7*16]{}, projection[7*256]{};
    for (int i=0; i<56; ++i) {
        const int anchor = int(rng() % draft.vocab_size);
        const int rows = 1 + i%7;
        const bool subset = i%2;
        const float threshold = (i/2)%2 ? .20f : 0.f;
        for (float& x : projection) x = (int(rng()%129)-64) * (1.f/32.f);
        if (i == 0) std::fill_n(projection, 7*256, 0.f);
        for (int m=0;m<rows;++m) for (int k=0;k<16;++k) {
            const int candidate = int(rng() % (subset ? 2048 : draft.vocab_size));
            ids[m*64+k] = candidate;
            mapped[m*16+k] = subset ? draft.h_draft_vocab[candidate] : candidate;
            values[m*64+k] = dense[m*16+k] = i==0 ? 0.f : (int(rng()%257)-128)/16.f;
        }
        const int retained = draft.run_candidate_selector(anchor,rows,16,projection,mapped,dense,ref,threshold);
        CHECK(cudaMemcpy(draft.d_sel_h,projection,sizeof(projection),cudaMemcpyHostToDevice)==cudaSuccess);
        int *d_ids = gpu_copy(ids,7*64);
        float *d_values = gpu_copy(values,7*64);
        int got = draft.select_device(anchor,rows,16,subset,d_ids,d_values,gpu,threshold,nullptr);
        CHECK(got==retained);
        for (int j=0;j<got;++j) CHECK(gpu[j]==ref[j]);
        cudaFree(d_ids);
        cudaFree(d_values);
    }
    printf("PASS GPU selector: %s, 56 conditional chains\n",pack);
}

static void attention() {
    constexpr int dim = 128, rows = 8, window = 2048;
    std::vector<half> keys(window*dim), values(window*dim);
    std::vector<float> q(rows*dim), k(rows*dim), v(rows*dim), y(rows*dim);
    std::mt19937 rng(14);
    auto sample = [&]() { return (int(rng()%65)-32)/32.f; };
    for (auto& x : keys) x = __float2half(sample());
    for (auto& x : values) x = __float2half(sample());
    for (auto& x : q) x=sample();
    for (auto& x : k) x=sample();
    for (auto& x : v) x=sample();
    auto* kc = gpu_copy(keys.data(),keys.size());
    auto* vc = gpu_copy(values.data(),values.size());
    auto* dq = gpu_copy(q.data(),q.size());
    auto* dk = gpu_copy(k.data(),k.size());
    auto* dv = gpu_copy(v.data(),v.size());
    auto* dy = gpu_copy(y.data(),y.size());
    for (int pos : {0,3,9,2040,2047,2048,2050,4099}) for (int causal : {0,1}) {
        k_df2_block_attn<<<dim3(1,rows),dim>>>(dq,dk,dv,kc,vc,dy,1,1,dim,window,pos,rows,dim,dim,causal);
        CHECK(cudaMemcpy(y.data(),dy,y.size()*sizeof(float),cudaMemcpyDeviceToHost)==cudaSuccess);
        for (int row=0;row<rows;++row) {
            double mass = 0.0, weighted[dim]{};
            for (int t=std::max(0,pos+row+1-window);t<pos+(causal ? row+1 : rows);++t) {
                int base = (t<pos ? t%window : t-pos) * dim;
                double dot=0;
                for (int j=0;j<dim;++j)
                    dot += q[row*dim+j] * (t<pos ? __half2float(keys[base+j]) : k[base+j]);
                double p=std::exp(dot/std::sqrt(double(dim)));
                mass += p;
                for (int j=0;j<dim;++j)
                    weighted[j] += p*(t<pos ? __half2float(values[base+j]) : v[base+j]);
            }
            for (int j=0;j<dim;++j) CHECK(std::abs(y[row*dim+j]-weighted[j]/mass) < 1e-5);
        }
    }
    cudaFree(kc); cudaFree(vc); cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dy);
    puts("PASS DFlash2 attention vs CPU: 16 ring and causal configurations");
}
int main(int argc, char** argv) {
    CHECK(argc>=2);
    attention();
    for (int i=1; i<argc; ++i) selector(argv[i]);
}
