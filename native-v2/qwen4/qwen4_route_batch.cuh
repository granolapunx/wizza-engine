#pragma once
// Header layout for a single PCIe transfer. Fixed offsets let graph replay
// handle a variable number of activation rows without copying unused rows.
struct RouteBatch {
    static constexpr int slots=160;
    int ids[slots];
    float weights[slots];
    unsigned resident[16];
    unsigned pad[48];  // 1536 bytes: preserve 256-byte alignment of the first activation
};
static_assert(sizeof(RouteBatch)==1536);
__global__ void warm_projection(const unsigned char *p, size_t bytes) {
    size_t off=(size_t(blockIdx.x)*blockDim.x+threadIdx.x)*128;
    if(off<bytes) asm volatile("prefetch.global.L2 [%0];" :: "l"(p+off));
}
// Per phase/width. Alternate ABBA pairs after graph selection and ignore
// the first launch of each arm (compilation, capture and page faults).
struct WeightTrial {
    int attempts=0;
    double latency[2][7]{};
    bool enabled=false;
    bool active() const {return attempts<16;}
    bool arm() const {return active()? ((attempts^(attempts>>1))&1):enabled;}
    bool submit(double ms) {
        if(!active() || !(ms>0)) return false;
        if(attempts>=2) latency[int(arm())][attempts/2-1]=ms;
        if(++attempts<16) return false;
        for(auto &a:latency) std::sort(a,a+7);
        enabled=latency[1][3] < .97*latency[0][3];
        return true;
    }
};
