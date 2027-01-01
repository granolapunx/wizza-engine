// Exact resident-bypass path for MXFP4 and Mixed-IQ (IQ2_XXS, IQ2_XS, IQ1_S, IQ2_S)
// expert pairs. One cold, unshared expert may run on CPU per layer while GPU executes
// the remaining rows. Callbacks run on a separate stream and never call CUDA.
namespace host_gguf {
#undef WIZZA_GGUF_QUAL
#define WIZZA_GGUF_QUAL
#include "gguf_numbers.cuh"
#undef WIZZA_GGUF_QUAL
#define WIZZA_GGUF_QUAL __device__
} // namespace host_gguf

constexpr int MAX_CPU_SPLIT = 8;

struct alignas(64) Exchange {
    int at, id;
    alignas(32) float input[D], hidden[F], result[D];
};
__global__ void split_one(const int *ids,const int *dest,int n,
                          const float *latent, Exchange *x,int *counter) {
    __shared__ int pick;
    if(!threadIdx.x) {
        pick=-1;
        for(int k=0;k<n;++k) {
            if(dest[k]>=0) continue;
            pick=k;
            x->id=ids[k];
            (*counter)++;
            break;
        }
        x->at=pick;
    }
    __syncthreads();
    if(pick>=0) for(int i=threadIdx.x;i<D;i+=blockDim.x) x->input[i]=latent[(pick/K)*P+i];
}
__global__ void split_many(const int *ids,const int *dest,int n,int cap,
                           const float *latent, Exchange *xs,int *counter) {
    __shared__ int picks[MAX_CPU_SPLIT];
    __shared__ int n_pick;
    if(!threadIdx.x) {
        int c=0;
        for(int s=0;s<MAX_CPU_SPLIT;++s) { picks[s]=-1; xs[s].at=-1; }
        for(int k=0;k<n && c<cap;++k) {
            if(dest[k]>=0) continue;
            picks[c]=k;
            xs[c].at=k;
            xs[c].id=ids[k];
            c++;
        }
        n_pick=c;
        if(c) (*counter)+=c;
    }
    __syncthreads();
    for(int s=0;s<n_pick;++s) {
        int pk=picks[s];
        const float *src=latent+(pk/K)*P;
        float *dst=xs[s].input;
        for(int i=threadIdx.x;i<D;i+=blockDim.x) dst[i]=src[i];
    }
}
__global__ void act_many(Exchange *xs) {
    int s=blockIdx.y;
    if(xs[s].at<0) return;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=F) return;
    float y=fmaxf(0.f,16.f*tanhf(xs[s].hidden[i]/16.f));
    xs[s].hidden[i]=y*y;
}
__global__ void join_one(const Exchange *x,float *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int k=x->at;
    if(k>=0 && i<D) out[(k/K)*P+(k%K)*D+i]=x->result[i];
}
__global__ void join_many(const Exchange *xs,float *out) {
    int s=blockIdx.y;
    int k=xs[s].at;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=0 && i<D) out[(k/K)*P+(k%K)*D+i]=xs[s].result[i];
}

static inline uint16_t host_u16(const byte_t *p) {
    return uint16_t(p[0] | (unsigned(p[1]) << 8));
}
static inline uint32_t host_u32(const byte_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
static constexpr uint8_t HOST_SIGN7_LUT[128] = {
    0x00,0x81,0x82,0x03,0x84,0x05,0x06,0x87,0x88,0x09,0x0a,0x8b,0x0c,0x8d,0x8e,0x0f,
    0x90,0x11,0x12,0x93,0x14,0x95,0x96,0x17,0x18,0x99,0x9a,0x1b,0x9c,0x1d,0x1e,0x9f,
    0xa0,0x21,0x22,0xa3,0x24,0xa5,0xa6,0x27,0x28,0xa9,0xaa,0x2b,0xac,0x2d,0x2e,0xaf,
    0x30,0xb1,0xb2,0x33,0xb4,0x35,0x36,0xb7,0xb8,0x39,0x3a,0xbb,0x3c,0xbd,0xbe,0x3f,
    0xc0,0x41,0x42,0xc3,0x44,0xc5,0xc6,0x47,0x48,0xc9,0xca,0x4b,0xcc,0x4d,0x4e,0xcf,
    0x50,0xd1,0xd2,0x53,0xd4,0x55,0x56,0xd7,0xd8,0x59,0x5a,0xdb,0x5c,0xdd,0xde,0x5f,
    0x60,0xe1,0xe2,0x63,0xe4,0x65,0x66,0xe7,0xe8,0x69,0x6a,0xeb,0x6c,0xed,0xee,0x6f,
    0xf0,0x71,0x72,0xf3,0x74,0xf5,0xf6,0x77,0x78,0xf9,0xfa,0x7b,0xfc,0x7d,0x7e,0xff,
};
static inline unsigned host_sign_byte(unsigned s) {
    return HOST_SIGN7_LUT[s & 127u];
}
static inline float host_fp16_to_fp32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            int e = 127 - 14;
            while (!(mant & 0x400u)) { mant <<= 1; --e; }
            mant &= 0x3ffu;
            u = sign | (uint32_t(e) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &u, sizeof(out));
    return out;
}
static inline uint16_t host_fp32_to_fp16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t exp = (u >> 23) & 0xffu;
    uint32_t mant = u & 0x7fffffu;
    if (exp == 255u) return uint16_t(sign | 0x7c00u | (mant ? 1u : 0u));
    int e = int(exp) - 127 + 15;
    if (e >= 31) return uint16_t(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return uint16_t(sign);
        uint32_t m = mant | 0x800000u;
        int shift = 14 - e;
        uint32_t mask = (1u << shift) - 1u;
        uint32_t half_bit = 1u << (shift - 1);
        uint32_t rem = m & mask;
        uint32_t q = m >> shift;
        if (rem > half_bit || (rem == half_bit && (q & 1u))) ++q;
        return uint16_t(sign | q);
    }
    uint32_t rem = mant & 0x1fffu;
    uint32_t q = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        ++q;
        if (q == 0x400u) {
            q = 0;
            ++e;
            if (e >= 31) return uint16_t(sign | 0x7c00u);
        }
    }
    return uint16_t(sign | (uint32_t(e) << 10) | q);
}
static inline float reduce32_cuda_order(const float a[32]) {
    float p[16], q[8], r[4], u[2];
    for (int i = 0; i < 16; ++i) p[i] = a[i] + a[i + 16];
    for (int i = 0; i < 8; ++i)  q[i] = p[i] + p[i + 8];
    for (int i = 0; i < 4; ++i)  r[i] = q[i] + q[i + 4];
    for (int i = 0; i < 2; ++i)  u[i] = r[i] + r[i + 2];
    return u[0] + u[1];
}

struct CpuExperts {
    Exchange *h=nullptr, *device=nullptr;
    struct Work { CpuExperts *pool; const byte_t *p; int n, m, ty, cap = 1; };
    struct FusedWork { CpuExperts *pool; const byte_t *up_p, *dn_p; int up_ty, dn_ty, cap = 1; };
    struct PrefillJob { int expert_id, offset, count; };
    Work jobs[40][2]{};
    FusedWork fused_jobs[40]{};
    Exchange *cur_ex = nullptr;
    std::vector<std::thread> workers;
    std::condition_variable ready;
    std::mutex lock;
    std::atomic<bool> quit_flag{false};
    std::atomic<unsigned> gen_atomic{0};
    std::atomic<int> left_atomic{0};
    std::atomic<int> sleeping{0};
    const Work *task=nullptr;
    std::atomic<int> start{0};
    alignas(32) float xt[F];
    alignas(32) Act act_buf[F / 32];
    bool use_avx2 = false;
    bool use_avx512 = false;
    // Prefill batch mode (reuses worker pool without spin-wakeup contention).
    bool prefill_mode = false;
    const byte_t *pf_up = nullptr, *pf_dn = nullptr;
    int pf_up_ty = 0, pf_dn_ty = 0, pf_njobs = 0;
    const PrefillJob *pf_jobs = nullptr;
    const float *pf_xin = nullptr;
    float *pf_yout = nullptr;

    static bool type_supported(int ty) {
        return ty == 39 || ty == 16 || ty == 17 || ty == 19 || ty == 22;
    }
    static int row_stride(int ty, int n) {
        switch (ty) {
        case 39: return (n / 32) * 17;
        case 16: return (n / 256) * 66;
        case 17: return (n / 256) * 74;
        case 19: return (n / 256) * 50;
        case 22: return (n / 256) * 82;
        default: return 0;
        }
    }
    static bool has_avx2() {
#if defined(_M_X64)
        int cpu[4]; __cpuid(cpu,1);
        if((cpu[2]&0x38001000)!=0x38001000 || (_xgetbv(0)&6)!=6) return false;
        __cpuidex(cpu,7,0);
        return (cpu[1]&32)!=0;
#elif defined(__x86_64__)
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
        return false;
#endif
    }
    static bool has_avx512() {
#ifdef WIZZA_NEMO_HAVE_VNNI
        return nemo::vnni::has_avx512_vnni();
#else
        return false;
#endif
    }
    static bool supported() {
        // AVX-512 VNNI or AVX2+FMA fast path on x86_64; portable scalar fallback everywhere.
        return true;
    }
    static inline void act_cpu(float *hidden) {
        for (int i = 0; i < F; ++i) {
            float y = std::fmax(0.f, 16.f * std::tanh(hidden[i] * (1.f / 16.f)));
            hidden[i] = y * y;
        }
    }

    static void quantize_cpu(const float *x, Act *out, int n) {
        int ng = n / 32;
        for (int g = 0; g < ng; ++g) {
            const float *xg = x + 32 * g;
            float maxabs = 0.f;
            for (int i = 0; i < 32; ++i) {
                float a = std::fabs(xg[i]);
                if (a > maxabs) maxabs = a;
            }
            float d = maxabs / 127.f;
            out[g].scale = host_fp16_to_fp32(host_fp32_to_fp16(d));
            signed char *qb = reinterpret_cast<signed char *>(out[g].q);
            int s0 = 0, s1 = 0;
            if (d > 0.f) {
                for (int i = 0; i < 32; ++i) {
                    int qi = int(std::nearbyintf(xg[i] / d));
                    if (qi > 127) qi = 127;
                    else if (qi < -127) qi = -127;
                    qb[i] = static_cast<signed char>(qi);
                    if (i < 16) s0 += qi; else s1 += qi;
                }
            } else {
                memset(qb, 0, 32);
            }
            out[g].qsum16[0] = static_cast<short>(s0);
            out[g].qsum16[1] = static_cast<short>(s1);
        }
    }

#if defined(_M_X64) || defined(__x86_64__)
#if defined(__x86_64__) && !defined(_MSC_VER)
    __attribute__((target("avx2,fma")))
#endif
    static float dot_mxfp4_avx2(const byte_t *p,const float *x,int n) {
        // Lane j accumulates blocks j, j+32, ... in CUDA order.
        constexpr int lut[8]={0,1,2,3,4,6,8,12};
        const auto values=_mm256_loadu_si256((const __m256i*)lut);
        const auto off=_mm256_setr_epi32(0,17,34,51,68,85,102,119);
        __m256 acc[4]={};
        for(int j=0;j<n/32;j+=8) {
            auto a=p+17*j;
            auto u=_mm256_i32gather_epi32((const int*)a,off,1);
            auto e=_mm256_and_si256(u,_mm256_set1_epi32(255));
            // Production CUDA is built with --use_fast_math (FTZ).
            auto d=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_max_epi32(
                _mm256_sub_epi32(e,_mm256_set1_epi32(1)),_mm256_setzero_si256()),23));
            auto s=acc[(j/8)%4];
            __m256i packed[4];
            for(int k=0;k<4;k++)
                packed[k]=_mm256_i32gather_epi32((const int*)(a+1+k*4),off,1);
            for(int t=0;t<32;t++) {
                auto q=_mm256_srl_epi32(packed[t%16/4],_mm_cvtsi32_si128((t%4)*8+(t/16)*4));
                auto sign=_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(q,_mm256_set1_epi32(8)),28));
                auto mag=_mm256_cvtepi32_ps(_mm256_permutevar8x32_epi32(values,q));
                auto weight=_mm256_mul_ps(d,_mm256_xor_ps(mag,sign));
                s=_mm256_fmadd_ps(weight,_mm256_load_ps(x+j*32+t*8),s);
            }
            acc[(j/8)%4]=s;
        }
        auto s=_mm256_add_ps(_mm256_add_ps(acc[0],acc[2]),_mm256_add_ps(acc[1],acc[3]));
        auto a=_mm_add_ps(_mm256_castps256_ps128(s),_mm256_extractf128_ps(s,1));
        a=_mm_add_ps(a,_mm_movehl_ps(a,a));
        return _mm_cvtss_f32(_mm_add_ss(a,_mm_shuffle_ps(a,a,0x55)));
    }

#if defined(__x86_64__) && !defined(_MSC_VER)
    __attribute__((target("avx2,fma,f16c")))
#endif
    static inline float fma_ss(float a, float b, float c) {
        return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
    }
#if defined(__x86_64__) && !defined(_MSC_VER)
    __attribute__((target("avx2,fma,f16c")))
#endif
    static inline float f16_ss(uint16_t h) {
        return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(h))));
    }
#if defined(__x86_64__) && !defined(_MSC_VER)
    __attribute__((target("avx2,fma,f16c")))
#endif
    static inline float reduce32_avx2(const float lane_acc[32]) {
        __m256 v0 = _mm256_load_ps(lane_acc);
        __m256 v1 = _mm256_load_ps(lane_acc + 8);
        __m256 v2 = _mm256_load_ps(lane_acc + 16);
        __m256 v3 = _mm256_load_ps(lane_acc + 24);
        __m256 s = _mm256_add_ps(_mm256_add_ps(v0, v2), _mm256_add_ps(v1, v3));
        __m128 a = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
        a = _mm_add_ps(a, _mm_movehl_ps(a, a));
        return _mm_cvtss_f32(_mm_add_ss(a, _mm_shuffle_ps(a, a, 0x55)));
    }

#if defined(__x86_64__) && !defined(_MSC_VER)
    __attribute__((target("avx2,fma,f16c")))
#endif
    static inline __m256i expand_32_signs_avx2(uint32_t s32, __m256i shuf_mask, __m256i bit_mask, __m256i ones8) {
        __m256i vs = _mm256_set1_epi32(static_cast<int>(s32));
        __m256i sh = _mm256_shuffle_epi8(vs, shuf_mask);
        __m256i neg = _mm256_cmpeq_epi8(_mm256_and_si256(sh, bit_mask), bit_mask);
        return _mm256_or_si256(neg, ones8);
    }

#if defined(__x86_64__) && !defined(_MSC_VER)
    __attribute__((target("avx2,fma,f16c")))
#endif
    static float dot_iq2xxs_avx2(const byte_t *row, const Act *act, int n) {
        alignas(32) float lane_acc[32] = {};
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i ones8 = _mm256_set1_epi8(1);
        const __m256i shuf_mask = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
        const __m256i bit_mask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
        int nb = n / 256;
        for (int sb = 0; sb < nb; ++sb) {
            const byte_t *b = row + sb * 66;
            float bd = f16_ss(host_u16(b)) * 0.25f;
            int lane_base = (sb & 3) * 8;
            for (int u = 0; u < 8; ++u) {
                const byte_t *q = b + 2 + 8 * u;
                uint32_t q_idx = host_u32(q);
                uint32_t bits = host_u32(q + 4);
                float d = bd * (0.5f + float(bits >> 28));
                uint64_t g0 = host_gguf::iq2xxs_grid[q_idx & 255u];
                uint64_t g1 = host_gguf::iq2xxs_grid[(q_idx >> 8) & 255u];
                uint64_t g2 = host_gguf::iq2xxs_grid[(q_idx >> 16) & 255u];
                uint64_t g3 = host_gguf::iq2xxs_grid[(q_idx >> 24) & 255u];
                uint32_t s32 = HOST_SIGN7_LUT[bits & 127u] |
                               (uint32_t(HOST_SIGN7_LUT[(bits >> 7) & 127u]) << 8) |
                               (uint32_t(HOST_SIGN7_LUT[(bits >> 14) & 127u]) << 16) |
                               (uint32_t(HOST_SIGN7_LUT[(bits >> 21) & 127u]) << 24);
                const Act &aj = act[sb * 8 + u];
                __m256i vg = _mm256_set_epi64x(int64_t(g3), int64_t(g2), int64_t(g1), int64_t(g0));
                __m256i sgn = expand_32_signs_avx2(s32, shuf_mask, bit_mask, ones8);
                __m256i xa = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)aj.q), sgn);
                __m256i p16 = _mm256_maddubs_epi16(vg, xa);
                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                __m256i h32 = _mm256_hadd_epi32(p32, p32);
                int z0 = _mm256_extract_epi32(h32, 0);
                int z1 = _mm256_extract_epi32(h32, 1);
                int z2 = _mm256_extract_epi32(h32, 4);
                int z3 = _mm256_extract_epi32(h32, 5);
                float s = fma_ss(float(z3), d, fma_ss(float(z2), d, fma_ss(float(z1), d, float(z0) * d)));
                lane_acc[lane_base + u] = fma_ss(s, aj.scale, lane_acc[lane_base + u]);
            }
        }
        return reduce32_avx2(lane_acc);
    }

#if defined(__x86_64__) && !defined(_MSC_VER)
    __attribute__((target("avx2,fma,f16c")))
#endif
    static float dot_iq2xs_avx2(const byte_t *row, const Act *act, int n) {
        alignas(32) float lane_acc[32] = {};
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i ones8 = _mm256_set1_epi8(1);
        const __m256i shuf_mask = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
        const __m256i bit_mask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
        int nb = n / 256;
        for (int sb = 0; sb < nb; ++sb) {
            const byte_t *b = row + sb * 74;
            float bd = f16_ss(host_u16(b)) * 0.25f;
            int lane_base = (sb & 3) * 8;
            for (int u = 0; u < 8; ++u) {
                unsigned sc_u = b[66 + u];
                float d0 = bd * (0.5f + float(sc_u & 15u));
                float d1 = bd * (0.5f + float((sc_u >> 4) & 15u));
                const byte_t *q = b + 2 + 8 * u;
                unsigned i0 = host_u16(q), i1 = host_u16(q + 2), i2 = host_u16(q + 4), i3 = host_u16(q + 6);
                uint64_t g0 = host_gguf::iq2xs_grid[i0 & 511u];
                uint64_t g1 = host_gguf::iq2xs_grid[i1 & 511u];
                uint64_t g2 = host_gguf::iq2xs_grid[i2 & 511u];
                uint64_t g3 = host_gguf::iq2xs_grid[i3 & 511u];
                uint32_t s32 = HOST_SIGN7_LUT[(i0 >> 9) & 127u] |
                               (uint32_t(HOST_SIGN7_LUT[(i1 >> 9) & 127u]) << 8) |
                               (uint32_t(HOST_SIGN7_LUT[(i2 >> 9) & 127u]) << 16) |
                               (uint32_t(HOST_SIGN7_LUT[(i3 >> 9) & 127u]) << 24);
                const Act &aj = act[sb * 8 + u];
                __m256i vg = _mm256_set_epi64x(int64_t(g3), int64_t(g2), int64_t(g1), int64_t(g0));
                __m256i sgn = expand_32_signs_avx2(s32, shuf_mask, bit_mask, ones8);
                __m256i xa = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)aj.q), sgn);
                __m256i p16 = _mm256_maddubs_epi16(vg, xa);
                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                __m256i h32 = _mm256_hadd_epi32(p32, p32);
                int z0 = _mm256_extract_epi32(h32, 0);
                int z1 = _mm256_extract_epi32(h32, 1);
                int z2 = _mm256_extract_epi32(h32, 4);
                int z3 = _mm256_extract_epi32(h32, 5);
                float s = fma_ss(float(z3), d1, fma_ss(float(z2), d1, fma_ss(float(z1), d0, float(z0) * d0)));
                lane_acc[lane_base + u] = fma_ss(s, aj.scale, lane_acc[lane_base + u]);
            }
        }
        return reduce32_avx2(lane_acc);
    }

#if defined(__x86_64__) && !defined(_MSC_VER)
    __attribute__((target("avx2,fma,f16c")))
#endif
    static float dot_iq2s_avx2(const byte_t *row, const Act *act, int n) {
        alignas(32) float lane_acc[32] = {};
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i ones8 = _mm256_set1_epi8(1);
        const __m256i shuf_mask = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
            2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
        const __m256i bit_mask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
        int nb = n / 256;
        for (int sb = 0; sb < nb; ++sb) {
            const byte_t *b = row + sb * 82;
            float bd = f16_ss(host_u16(b)) * 0.25f;
            int lane_base = (sb & 3) * 8;
            for (int u = 0; u < 8; ++u) {
                unsigned qh_u = b[66 + u];
                unsigned sc_u = b[74 + u];
                float d0 = bd * (0.5f + float(sc_u & 15u));
                float d1 = bd * (0.5f + float((sc_u >> 4) & 15u));
                const byte_t *ql = b + 2 + 4 * u;
                uint64_t g0 = host_gguf::iq2s_grid[ql[0] | ((qh_u & 3u) << 8)];
                uint64_t g1 = host_gguf::iq2s_grid[ql[1] | (((qh_u >> 2) & 3u) << 8)];
                uint64_t g2 = host_gguf::iq2s_grid[ql[2] | (((qh_u >> 4) & 3u) << 8)];
                uint64_t g3 = host_gguf::iq2s_grid[ql[3] | (((qh_u >> 6) & 3u) << 8)];
                uint32_t s32 = host_u32(b + 34 + 4 * u);
                const Act &aj = act[sb * 8 + u];
                __m256i vg = _mm256_set_epi64x(int64_t(g3), int64_t(g2), int64_t(g1), int64_t(g0));
                __m256i sgn = expand_32_signs_avx2(s32, shuf_mask, bit_mask, ones8);
                __m256i xa = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)aj.q), sgn);
                __m256i p16 = _mm256_maddubs_epi16(vg, xa);
                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                __m256i h32 = _mm256_hadd_epi32(p32, p32);
                int z0 = _mm256_extract_epi32(h32, 0);
                int z1 = _mm256_extract_epi32(h32, 1);
                int z2 = _mm256_extract_epi32(h32, 4);
                int z3 = _mm256_extract_epi32(h32, 5);
                float s = fma_ss(float(z3), d1, fma_ss(float(z2), d1, fma_ss(float(z1), d0, float(z0) * d0)));
                lane_acc[lane_base + u] = fma_ss(s, aj.scale, lane_acc[lane_base + u]);
            }
        }
        return reduce32_avx2(lane_acc);
    }

#if defined(__x86_64__) && !defined(_MSC_VER)
    __attribute__((target("avx2,fma,f16c")))
#endif
    static float dot_iq1s_avx2(const byte_t *row, const Act *act, int n) {
        alignas(32) float lane_acc[32] = {};
        const __m256i ones8 = _mm256_set1_epi8(1);
        const __m256i ones16 = _mm256_set1_epi16(1);
        int nb = n / 256;
        for (int sb = 0; sb < nb; ++sb) {
            const byte_t *b = row + sb * 50;
            float bd = f16_ss(host_u16(b));
            int lane_base = (sb & 3) * 8;
            for (int g = 0; g < 8; ++g) {
                unsigned m = host_u16(b + 34 + 2 * g);
                float scale = bd * float(1 + 2 * ((m >> 12) & 7u));
                float delta = (m >> 15) ? -0.125f : 0.125f;
                const byte_t *ql = b + 2 + 4 * g;
                uint64_t g0 = host_gguf::iq1s_grid[ql[0] | ((m & 7u) << 8)];
                uint64_t g1 = host_gguf::iq1s_grid[ql[1] | (((m >> 3) & 7u) << 8)];
                uint64_t g2 = host_gguf::iq1s_grid[ql[2] | (((m >> 6) & 7u) << 8)];
                uint64_t g3 = host_gguf::iq1s_grid[ql[3] | (((m >> 9) & 7u) << 8)];
                const Act &aj = act[sb * 8 + g];
                __m256i vg = _mm256_set_epi64x(int64_t(g3), int64_t(g2), int64_t(g1), int64_t(g0));
                __m256i p8 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)aj.q), vg);
                __m256i p16 = _mm256_maddubs_epi16(ones8, p8);
                __m256i p32 = _mm256_madd_epi16(p16, ones16);
                __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256(p32, 1));
                s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x4e));
                s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0xb1));
                int z = _mm_cvtsi128_si32(s128);
                int qsum = int(aj.qsum16[0]) + int(aj.qsum16[1]);
                lane_acc[lane_base + g] = fma_ss(scale * fma_ss(delta, float(qsum), float(z)), aj.scale, lane_acc[lane_base + g]);
            }
        }
        return reduce32_avx2(lane_acc);
    }
#endif

    // Portable scalar reference kernels (ARM64 / non-AVX2 fallback, exact CUDA order).
    static float dot_mxfp4_scalar(const byte_t *row, const float *x, int n) {
        constexpr int lut[8] = {0, 1, 2, 3, 4, 6, 8, 12};
        float lane_acc[32] = {};
        for (int j = 0; j < n / 32; ++j) {
            const byte_t *b = row + 17 * j;
            unsigned e = b[0];
            uint32_t bits = e > 1 ? ((e - 1u) << 23) : 0u;
            float d;
            memcpy(&d, &bits, 4);
            float s = lane_acc[j & 31];
            const float *xj = x + 32 * j;
            for (int h = 0; h < 32; ++h) {
                unsigned q = (b[1 + (h & 15)] >> (4 * (h >> 4))) & 15u;
                float w = d * float((q & 8u) ? -lut[q & 7u] : lut[q & 7u]);
                s = std::fmaf(w, xj[h], s);
            }
            lane_acc[j & 31] = s;
        }
        return reduce32_cuda_order(lane_acc);
    }
    static float dot_iq_scalar(int ty, const byte_t *row, const Act *act, int n) {
        float lane_acc[32] = {};
        int nb = n / 256;
        for (int sb = 0; sb < nb; ++sb) {
            int lane_base = (sb & 3) * 8;
            if (ty == 16) {
                const byte_t *b = row + sb * 66;
                float bd = host_fp16_to_fp32(host_u16(b)) * 0.25f;
                for (int u = 0; u < 8; ++u) {
                    const byte_t *q = b + 2 + 8 * u;
                    uint32_t q_idx = host_u32(q), bits = host_u32(q + 4);
                    float d = bd * (0.5f + float(bits >> 28));
                    const Act &aj = act[sb * 8 + u];
                    const signed char *qb = reinterpret_cast<const signed char *>(aj.q);
                    float s = 0.f;
                    for (int i = 0; i < 4; ++i) {
                        uint64_t g = host_gguf::iq2xxs_grid[(q_idx >> (8 * i)) & 255u];
                        unsigned sb_byte = host_sign_byte((bits >> (7 * i)) & 127u);
                        int z = 0;
                        for (int k = 0; k < 8; ++k) {
                            int w = int((g >> (8 * k)) & 255u);
                            if ((sb_byte >> k) & 1u) w = -w;
                            z += w * int(qb[8 * i + k]);
                        }
                        s = std::fmaf(float(z), d, s);
                    }
                    lane_acc[lane_base + u] = std::fmaf(s, aj.scale, lane_acc[lane_base + u]);
                }
            } else if (ty == 17) {
                const byte_t *b = row + sb * 74;
                float bd = host_fp16_to_fp32(host_u16(b)) * 0.25f;
                for (int u = 0; u < 8; ++u) {
                    unsigned sc_u = b[66 + u];
                    float d0 = bd * (0.5f + float(sc_u & 15u));
                    float d1 = bd * (0.5f + float((sc_u >> 4) & 15u));
                    const Act &aj = act[sb * 8 + u];
                    const signed char *qb = reinterpret_cast<const signed char *>(aj.q);
                    float s = 0.f;
                    for (int i = 0; i < 4; ++i) {
                        unsigned idx = host_u16(b + 2 + 2 * (4 * u + i));
                        uint64_t g = host_gguf::iq2xs_grid[idx & 511u];
                        unsigned sb_byte = host_sign_byte(idx >> 9);
                        int z = 0;
                        for (int k = 0; k < 8; ++k) {
                            int w = int((g >> (8 * k)) & 255u);
                            if ((sb_byte >> k) & 1u) w = -w;
                            z += w * int(qb[8 * i + k]);
                        }
                        s = std::fmaf(float(z), i < 2 ? d0 : d1, s);
                    }
                    lane_acc[lane_base + u] = std::fmaf(s, aj.scale, lane_acc[lane_base + u]);
                }
            } else if (ty == 22) {
                const byte_t *b = row + sb * 82;
                float bd = host_fp16_to_fp32(host_u16(b)) * 0.25f;
                for (int u = 0; u < 8; ++u) {
                    unsigned qh_u = b[66 + u], sc_u = b[74 + u];
                    float d0 = bd * (0.5f + float(sc_u & 15u));
                    float d1 = bd * (0.5f + float((sc_u >> 4) & 15u));
                    const Act &aj = act[sb * 8 + u];
                    const signed char *qb = reinterpret_cast<const signed char *>(aj.q);
                    float s = 0.f;
                    for (int i = 0; i < 4; ++i) {
                        unsigned idx = b[2 + 4 * u + i] | (((qh_u >> (2 * i)) & 3u) << 8);
                        uint64_t g = host_gguf::iq2s_grid[idx];
                        unsigned sb_byte = b[34 + 4 * u + i];
                        int z = 0;
                        for (int k = 0; k < 8; ++k) {
                            int w = int((g >> (8 * k)) & 255u);
                            if ((sb_byte >> k) & 1u) w = -w;
                            z += w * int(qb[8 * i + k]);
                        }
                        s = std::fmaf(float(z), i < 2 ? d0 : d1, s);
                    }
                    lane_acc[lane_base + u] = std::fmaf(s, aj.scale, lane_acc[lane_base + u]);
                }
            } else if (ty == 19) {
                const byte_t *b = row + sb * 50;
                float bd = host_fp16_to_fp32(host_u16(b));
                for (int g = 0; g < 8; ++g) {
                    unsigned m = host_u16(b + 34 + 2 * g);
                    float scale = bd * float(1 + 2 * ((m >> 12) & 7u));
                    float delta = (m >> 15) ? -0.125f : 0.125f;
                    const Act &aj = act[sb * 8 + g];
                    const signed char *qb = reinterpret_cast<const signed char *>(aj.q);
                    int z = 0;
                    for (int i = 0; i < 4; ++i) {
                        unsigned code = b[2 + 4 * g + i] | (((m >> (3 * i)) & 7u) << 8);
                        uint64_t grid = host_gguf::iq1s_grid[code];
                        for (int k = 0; k < 8; ++k)
                            z += int(int8_t(grid >> (8 * k))) * int(qb[8 * i + k]);
                    }
                    int qsum = int(aj.qsum16[0]) + int(aj.qsum16[1]);
                    lane_acc[lane_base + g] = std::fmaf(scale * std::fmaf(delta, float(qsum), float(z)), aj.scale, lane_acc[lane_base + g]);
                }
            }
        }
        return reduce32_cuda_order(lane_acc);
    }

    float eval_row(int ty, const byte_t *row, const float *x_raw, int n) const {
#if defined(_M_X64) || defined(__x86_64__)
        if (use_avx2) {
            switch (ty) {
            case 39: return dot_mxfp4_avx2(row, xt, n);
            case 16: return dot_iq2xxs_avx2(row, act_buf, n);
            case 17: return dot_iq2xs_avx2(row, act_buf, n);
            case 22: return dot_iq2s_avx2(row, act_buf, n);
            case 19: return dot_iq1s_avx2(row, act_buf, n);
            default: return 0.f;
            }
        }
#endif
        if (ty == 39) return dot_mxfp4_scalar(row, x_raw, n);
        return dot_iq_scalar(ty, row, act_buf, n);
    }

    void run(const Work &w) {
#if defined(_M_X64) || defined(__x86_64__)
        const auto old=_mm_getcsr();
        _mm_setcsr((old & ~0x6000u) | 0x8040u);
#endif
        Exchange *ex = cur_ex ? cur_ex : h;
        auto y=w.n==D ? ex->hidden : ex->result;
        const float *x_raw=w.n==D ? ex->input : ex->hidden;
        int stride=row_stride(w.ty, w.n);
        auto p=w.p+size_t(ex->id)*w.m*stride;
        int chunk=w.n==D ? 64 : 16;
        for(int lo=start.fetch_add(chunk);lo<w.m;lo=start.fetch_add(chunk)) {
            int hi = std::min(w.m, lo + chunk);
#ifdef WIZZA_NEMO_HAVE_VNNI
            if (use_avx512 && nemo::vnni::eval_rows_vnni(
                    w.ty, p, stride, w.n, lo, hi,
                    reinterpret_cast<const nemo::vnni::ActView *>(act_buf), xt, y)) {
                continue;
            }
#endif
            for(int i=lo;i<hi;i++)
                y[i]=eval_row(w.ty, p+size_t(i)*stride, x_raw, w.n);
        }
#if defined(_M_X64) || defined(__x86_64__)
        _mm_setcsr(old);
#endif
    }
    void run_prefill_worker() {
#if defined(_M_X64) || defined(__x86_64__)
        const auto old = _mm_getcsr();
        _mm_setcsr((old & ~0x6000u) | 0x8040u);
#endif
        const int up_stride = row_stride(pf_up_ty, D);
        const int dn_stride = row_stride(pf_dn_ty, F);
        alignas(32) float loc_hidden[F];
        alignas(32) float loc_xt[F];
        alignas(32) Act loc_act[F / 32];
        for (int j = start.fetch_add(1, std::memory_order_relaxed); j < pf_njobs;
             j = start.fetch_add(1, std::memory_order_relaxed)) {
            const PrefillJob &job = pf_jobs[j];
            const byte_t *up_base = pf_up + size_t(job.expert_id) * F * up_stride;
            const byte_t *dn_base = pf_dn + size_t(job.expert_id) * D * dn_stride;
            for (int c = 0; c < job.count; ++c) {
                const float *x_in = pf_xin + size_t(job.offset + c) * D;
                float *y_out = pf_yout + size_t(job.offset + c) * D;
                if (pf_up_ty == 39) {
                    if (use_avx2 || use_avx512) {
                        for (int i = 0; i < D; i += 256)
                            for (int jj = 0; jj < 32; ++jj)
                                for (int k = 0; k < 8; ++k) loc_xt[i + 8 * jj + k] = x_in[i + 32 * k + jj];
                    }
                } else {
#ifdef WIZZA_NEMO_HAVE_VNNI
                    if (use_avx512)
                        nemo::vnni::quantize_avx512(x_in, reinterpret_cast<nemo::vnni::ActView *>(loc_act), D);
                    else
#endif
                        quantize_cpu(x_in, loc_act, D);
                }
                bool did_up = false;
#ifdef WIZZA_NEMO_HAVE_VNNI
                if (use_avx512)
                    did_up = nemo::vnni::eval_rows_vnni(
                        pf_up_ty, up_base, up_stride, D, 0, F,
                        reinterpret_cast<const nemo::vnni::ActView *>(loc_act), loc_xt, loc_hidden);
#endif
                if (!did_up) {
                    for (int r = 0; r < F; ++r) {
                        const byte_t *row = up_base + size_t(r) * up_stride;
#if defined(_M_X64) || defined(__x86_64__)
                        if (use_avx2) {
                            switch (pf_up_ty) {
                            case 39: loc_hidden[r] = dot_mxfp4_avx2(row, loc_xt, D); break;
                            case 16: loc_hidden[r] = dot_iq2xxs_avx2(row, loc_act, D); break;
                            case 17: loc_hidden[r] = dot_iq2xs_avx2(row, loc_act, D); break;
                            case 22: loc_hidden[r] = dot_iq2s_avx2(row, loc_act, D); break;
                            case 19: loc_hidden[r] = dot_iq1s_avx2(row, loc_act, D); break;
                            default: loc_hidden[r] = 0.f; break;
                            }
                        } else
#endif
                        {
                            loc_hidden[r] = (pf_up_ty == 39)
                                ? dot_mxfp4_scalar(row, x_in, D)
                                : dot_iq_scalar(pf_up_ty, row, loc_act, D);
                        }
                    }
                }
                act_cpu(loc_hidden);
                if (pf_dn_ty == 39) {
                    if (use_avx2 || use_avx512) {
                        for (int i = 0; i < F; i += 256)
                            for (int jj = 0; jj < 32; ++jj)
                                for (int k = 0; k < 8; ++k) loc_xt[i + 8 * jj + k] = loc_hidden[i + 32 * k + jj];
                    }
                } else {
#ifdef WIZZA_NEMO_HAVE_VNNI
                    if (use_avx512)
                        nemo::vnni::quantize_avx512(loc_hidden, reinterpret_cast<nemo::vnni::ActView *>(loc_act), F);
                    else
#endif
                        quantize_cpu(loc_hidden, loc_act, F);
                }
                bool did_dn = false;
#ifdef WIZZA_NEMO_HAVE_VNNI
                if (use_avx512)
                    did_dn = nemo::vnni::eval_rows_vnni(
                        pf_dn_ty, dn_base, dn_stride, F, 0, D,
                        reinterpret_cast<const nemo::vnni::ActView *>(loc_act), loc_xt, y_out);
#endif
                if (!did_dn) {
                    for (int r = 0; r < D; ++r) {
                        const byte_t *row = dn_base + size_t(r) * dn_stride;
#if defined(_M_X64) || defined(__x86_64__)
                        if (use_avx2) {
                            switch (pf_dn_ty) {
                            case 39: y_out[r] = dot_mxfp4_avx2(row, loc_xt, F); break;
                            case 16: y_out[r] = dot_iq2xxs_avx2(row, loc_act, F); break;
                            case 17: y_out[r] = dot_iq2xs_avx2(row, loc_act, F); break;
                            case 22: y_out[r] = dot_iq2s_avx2(row, loc_act, F); break;
                            case 19: y_out[r] = dot_iq1s_avx2(row, loc_act, F); break;
                            default: y_out[r] = 0.f; break;
                            }
                        } else
#endif
                        {
                            y_out[r] = (pf_dn_ty == 39)
                                ? dot_mxfp4_scalar(row, loc_hidden, F)
                                : dot_iq_scalar(pf_dn_ty, row, loc_act, F);
                        }
                    }
                }
            }
        }
#if defined(_M_X64) || defined(__x86_64__)
        _mm_setcsr(old);
#endif
    }
    void init(int count) {
        use_avx2 = has_avx2();
        use_avx512 = has_avx512();
        for(int i=1;i<count;i++) workers.emplace_back([this](){
            unsigned seen=0;
            while(true) {
                unsigned g = gen_atomic.load(std::memory_order_acquire);
                if (g == seen) {
                    for (int spin = 0; spin < 48000; ++spin) {
                        g = gen_atomic.load(std::memory_order_acquire);
                        if (g != seen || quit_flag.load(std::memory_order_relaxed)) break;
#if defined(_M_X64) || defined(__x86_64__)
                        _mm_pause();
#endif
                    }
                }
                if (quit_flag.load(std::memory_order_acquire)) return;
                if (g == seen) {
                    std::unique_lock<std::mutex> guard(lock);
                    sleeping.fetch_add(1, std::memory_order_seq_cst);
                    ready.wait(guard, [&]() {
                        return quit_flag.load(std::memory_order_seq_cst) ||
                               gen_atomic.load(std::memory_order_seq_cst) != seen;
                    });
                    sleeping.fetch_sub(1, std::memory_order_seq_cst);
                    if (quit_flag.load(std::memory_order_acquire)) return;
                    g = gen_atomic.load(std::memory_order_acquire);
                }
                seen = g;
                if (prefill_mode) run_prefill_worker();
                else run(*task);
                left_atomic.fetch_sub(1, std::memory_order_release);
            }
        });
    }
    ~CpuExperts(){
        {
            std::lock_guard<std::mutex> guard(lock);
            quit_flag.store(true, std::memory_order_seq_cst);
        }
        ready.notify_all();
        for(auto &t:workers) t.join();
    }
    void prep_input(int ty, const float *x, int n) {
        if (ty == 39) {
            if (use_avx2 || use_avx512) {
                for (int i = 0; i < n; i += 256)
                    for (int j = 0; j < 32; j++)
                        for (int k = 0; k < 8; k++) xt[i + 8 * j + k] = x[i + 32 * k + j];
            }
        } else {
#if defined(_M_X64) || defined(__x86_64__)
            const auto old = _mm_getcsr();
            _mm_setcsr((old & ~0x6000u) | 0x8040u);
#endif
#ifdef WIZZA_NEMO_HAVE_VNNI
            if (use_avx512)
                nemo::vnni::quantize_avx512(x, reinterpret_cast<nemo::vnni::ActView *>(act_buf), n);
            else
#endif
                quantize_cpu(x, act_buf, n);
#if defined(_M_X64) || defined(__x86_64__)
            _mm_setcsr(old);
#endif
        }
    }
    void dispatch_one_ex(const Work &w) {
        task = &w;
        prefill_mode = false;
        start.store(0, std::memory_order_relaxed);
        int nw = int(workers.size());
        if (nw > 0) {
            left_atomic.store(nw, std::memory_order_relaxed);
            gen_atomic.fetch_add(1, std::memory_order_seq_cst);
            if (sleeping.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> guard(lock);
                ready.notify_all();
            }
        }
        run(w);
        while (left_atomic.load(std::memory_order_acquire) > 0) {
#if defined(_M_X64) || defined(__x86_64__)
            _mm_pause();
#endif
        }
    }
    void dispatch(const Work &w) {
        int cap = w.cap > MAX_CPU_SPLIT ? MAX_CPU_SPLIT : (w.cap < 1 ? 1 : w.cap);
        for (int s = 0; s < cap; ++s) {
            Exchange *ex = h + s;
            if (ex->at < 0) continue;
            cur_ex = ex;
            auto x = w.n == D ? ex->input : ex->hidden;
            prep_input(w.ty, x, w.n);
            dispatch_one_ex(w);
        }
        cur_ex = nullptr;
    }
    void dispatch_fused(const FusedWork &fw) {
        int cap = fw.cap > MAX_CPU_SPLIT ? MAX_CPU_SPLIT : (fw.cap < 1 ? 1 : fw.cap);
        Work wu{this, fw.up_p, D, F, fw.up_ty, cap};
        Work wd{this, fw.dn_p, F, D, fw.dn_ty, cap};
        for (int s = 0; s < cap; ++s) {
            Exchange *ex = h + s;
            if (ex->at < 0) continue;
            cur_ex = ex;
            prep_input(fw.up_ty, ex->input, D);
            dispatch_one_ex(wu);
            act_cpu(ex->hidden);
            prep_input(fw.dn_ty, ex->hidden, F);
            dispatch_one_ex(wd);
        }
        cur_ex = nullptr;
    }
    void run_prefill_experts(const byte_t *up_p, const byte_t *dn_p, int up_ty, int dn_ty,
                             const PrefillJob *jobs_arr, int n_jobs,
                             const float *x_in, float *y_out) {
        if (n_jobs <= 0) return;
        pf_up = up_p; pf_dn = dn_p;
        pf_up_ty = up_ty; pf_dn_ty = dn_ty;
        pf_jobs = jobs_arr; pf_njobs = n_jobs;
        pf_xin = x_in; pf_yout = y_out;
        prefill_mode = true;
        start.store(0, std::memory_order_relaxed);
        int nw = int(workers.size());
        if (nw > 0) {
            left_atomic.store(nw, std::memory_order_relaxed);
            gen_atomic.fetch_add(1, std::memory_order_seq_cst);
            if (sleeping.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> guard(lock);
                ready.notify_all();
            }
        }
        run_prefill_worker();
        while (left_atomic.load(std::memory_order_acquire) > 0) {
#if defined(_M_X64) || defined(__x86_64__)
            _mm_pause();
#endif
        }
        prefill_mode = false;
    }
    static void CUDART_CB call(void *p) {
        auto &w=*static_cast<Work*>(p);
        w.pool->dispatch(w);
    }
    static void CUDART_CB call_fused(void *p) {
        auto &fw=*static_cast<FusedWork*>(p);
        fw.pool->dispatch_fused(fw);
    }
};
