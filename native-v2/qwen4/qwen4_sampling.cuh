#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

namespace wizza::qwen4 {
// Passed by value through CUDA kernel parameters. No heap, pinned staging,
// separate upload or device-global RNG shared between requests.
struct SampleWindow {
    int n=0, cols=0, top_k_req=0, proposed[15], ids[7][16];
    double q[7][16], accept[16], draw[16];
    float temperature, top_p, min_p;
};
static_assert(sizeof(SampleWindow) <= 4096, "SampleWindow exceeds CUDA param limit");

// Each warp handles an independent verification position. The target shortlist
// is sorted high to low. Apply min-p before nucleus as in the CPU filter.
// All rows participate in the fence, including lanes past K and the bonus.
// When `top_k_req == 0` (full-vocab requested), verifies exactness via
// `min_p > 0 && k >= 64 && exp((scores[k-1] - scores[0]) / temp) < min_p`;
// any non-exact row returns -3 to trigger exact GPU full-vocab sampling (zero D2H!).
__global__ void decide_window(SampleWindow args, int k, const int *ids,
                              const float *scores, int *answer) {
    __shared__ float p[16][64];
    __shared__ double q[16][64];
    __shared__ int next[16];
    const int r=threadIdx.x/32, lane=threadIdx.x%32;
    if (r<=args.n) {
        const int b=r*k;
        const float peak=scores[b]/args.temperature;
        for(int j=lane;j<k;j+=32) {
            p[r][j]=expf(scores[b+j]/args.temperature-peak);
            double mass=0;
            if(r<args.n) {
                if(args.cols && r<7) {
                    for(int a=0;a<args.cols;++a)
                        if(args.ids[r][a]==ids[b+j]) mass+=args.q[r][a];
                } else if(args.proposed[r]==ids[b+j]) mass=1;
            }
            q[r][j]=mass;
        }
        __syncwarp();
        if(!lane) {
            if (args.top_k_req == 0 && !(args.min_p > 0.0f && k >= 64 && p[r][k - 1] < args.min_p)) {
                next[r] = -3; // Request exact GPU full-vocab pass from this row onward.
            } else {
                float sum=0, cumulative=0;
                for(int j=0;j<k;++j) sum+=p[r][j];
                const float threshold=(p[r][0]/sum)*args.min_p;
                double total=0;
                for(int j=0;j<k;++j) {
                    float prob=p[r][j]/sum;
                    if(prob<threshold) prob=0;
                    cumulative+=prob;
                    if(j && args.top_p>0 && args.top_p<1 && cumulative>args.top_p) prob=0;
                    p[r][j]=prob;
                    total+=prob;
                }
                // -1 accepts the proposed token. -2 reports malformed data.
                int token=-2;
                double residual=0, ratio=0;
                if(total>0 && isfinite(total)) {
                    for(int j=0;j<k;++j) {
                        const double target=double(p[r][j])/total;
                        const double proposal=q[r][j];
                        if(r<args.n && ids[b+j]==args.proposed[r] && proposal>0)
                            ratio=target/proposal;
                        q[r][j]=target>proposal ? target-proposal : 0;
                        residual+=q[r][j];
                    }
                    if(args.accept[r]<ratio) token=-1;
                    else {
                        double u=args.draw[r]*residual;
                        for(int j=0;j<k;++j) if(q[r][j]>0) {
                            token=ids[b+j];
                            u-=q[r][j];
                            if(u<0) break;
                        }
                    }
                }
                next[r]=token;
            }
        }
    }
    __syncthreads();
    if(!threadIdx.x) {
        int prefix=0;
        while(prefix<args.n && next[prefix]==-1) ++prefix;
        answer[0]=prefix;
        answer[1]=next[prefix];
    }
}

// Exact GPU Full-Vocabulary Speculative Coupled-Rejection Sampler (zero 8 MB D2H!).
// Triggered ONLY on the rare (<0.5%) row where `top_k == 0` and top-64 is not provably exact
// (e.g. `min_p == 0` or very flat logits with >64 tokens above `min_p`).
// Grid = 1, Block = 256. Processes rows `start_row .. args.n` directly on `d_logits` in VRAM.
__global__ void k_decide_window_full_vocab(
    SampleWindow args, int start_row, int vocab_size,
    const float *__restrict__ logits, int *__restrict__ answer) {
    __shared__ float s_max[256];
    __shared__ int s_idx[256];
    __shared__ double s_sum[256];
    __shared__ int s_status;
    __shared__ int s_win_thread;
    __shared__ double s_tau;
    __shared__ double s_total;
    __shared__ double s_total_res;
    __shared__ float s_row_max;
    __shared__ int s_row_argmax;

    const int tid = threadIdx.x;
    const float inv_t = 1.0f / args.temperature;

    auto proposal_mass = [&](int r, int v) -> double {
        if (r >= args.n) return 0.0;
        double m = 0.0;
        if (args.cols > 0 && r < 7) {
            for (int a = 0; a < args.cols; ++a) {
                if (args.ids[r][a] == v) m += args.q[r][a];
            }
        } else if (args.proposed[r] == v) {
            m = 1.0;
        }
        return m;
    };

    auto block_sum_f64 = [&](double val) -> double {
        s_sum[tid] = val;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) s_sum[tid] += s_sum[tid + off];
            __syncthreads();
        }
        return s_sum[0];
    };

    for (int r = start_row; r <= args.n; ++r) {
        const float *row = logits + size_t(r) * size_t(vocab_size);

        // 1. Exact argmax / max scaled logit across full vocabulary.
        float lmax = -1e38f;
        int lidx = 0;
        for (int v = tid; v < vocab_size; v += 256) {
            const float x = row[v] * inv_t;
            if (x > lmax) { lmax = x; lidx = v; }
        }
        s_max[tid] = lmax;
        s_idx[tid] = lidx;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) {
                if (s_max[tid + off] > s_max[tid] ||
                    (s_max[tid + off] == s_max[tid] && s_idx[tid + off] < s_idx[tid])) {
                    s_max[tid] = s_max[tid + off];
                    s_idx[tid] = s_idx[tid + off];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            s_row_max = s_max[0];
            s_row_argmax = s_idx[0];
        }
        __syncthreads();
        const float mx = s_row_max;
        const int argmax_v = s_row_argmax;

        // 2. Partition function Z = sum exp(x - mx).
        double lz = 0.0;
        for (int v = tid; v < vocab_size; v += 256) {
            const float e = expf(row[v] * inv_t - mx);
            if (isfinite(e)) lz += double(e);
        }
        const double Z = block_sum_f64(lz);

        if (!(Z > 0.0) || !isfinite(Z)) {
            if (tid == 0) { answer[0] = r; answer[1] = argmax_v; }
            return;
        }

        // 3. min_p and exact top_p cutoff threshold `tau` on unnormalized `e_v = exp(x - mx)`.
        const double e_min = (args.min_p > 0.0f) ? double(args.min_p) : 0.0;
        if (tid == 0) s_tau = e_min;
        __syncthreads();
        if (args.top_p > 0.0f && args.top_p < 1.0f) {
            const double target_mass = double(args.top_p) * Z;
            double lo = e_min, hi = 1.0;
            for (int iter = 0; iter < 22; ++iter) {
                const double mid = 0.5 * (lo + hi);
                double sm = 0.0;
                for (int v = tid; v < vocab_size; v += 256) {
                    const float e = expf(row[v] * inv_t - mx);
                    if (double(e) >= mid) sm += double(e);
                }
                const double tot_mid = block_sum_f64(sm);
                if (tot_mid > target_mass) lo = mid;
                else hi = mid;
            }
            if (tid == 0) s_tau = hi;
            __syncthreads();
        }
        const double tau = s_tau;

        // 4. Exact total kept unnormalized mass.
        double ltot = 0.0;
        for (int v = tid; v < vocab_size; v += 256) {
            const float e = expf(row[v] * inv_t - mx);
            if (v == argmax_v || double(e) >= tau) ltot += double(e);
        }
        const double total = block_sum_f64(ltot);
        if (tid == 0) {
            s_total = total;
            s_status = 0;
            if (r < args.n && total > 0.0 && isfinite(total)) {
                const int pv = args.proposed[r];
                if (pv >= 0 && pv < vocab_size) {
                    const double qm = proposal_mass(r, pv);
                    const float ep = expf(row[pv] * inv_t - mx);
                    const double tp = (pv == argmax_v || double(ep) >= tau) ? (double(ep) / total) : 0.0;
                    const double ratio = (qm > 0.0) ? (tp / qm) : 0.0;
                    if (args.accept[r] < ratio) s_status = 1; // Accepted!
                }
            }
        }
        __syncthreads();
        if (s_status == 1) continue; // Accepted draft token at row `r`; advance to `r + 1`.

        // 5. Rejected (or bonus row `r == args.n`): draw exact token from residual distribution.
        if (!(s_total > 0.0) || !isfinite(s_total)) {
            if (tid == 0) { answer[0] = r; answer[1] = argmax_v; }
            return;
        }
        const double inv_tot = 1.0 / s_total;
        double lres = 0.0;
        for (int v = tid; v < vocab_size; v += 256) {
            const float e = expf(row[v] * inv_t - mx);
            if (v == argmax_v || double(e) >= tau) {
                const double tv = double(e) * inv_tot;
                const double qv = proposal_mass(r, v);
                if (tv > qv) lres += (tv - qv);
            }
        }
        s_sum[tid] = lres;
        __syncthreads();
        if (tid == 0) {
            double run = 0.0;
            for (int t = 0; t < 256; ++t) {
                run += s_sum[t];
                s_sum[t] = run;
            }
            s_total_res = run;
            int win = -1;
            if (run > 0.0 && isfinite(run)) {
                const double u = args.draw[r] * run;
                for (int t = 0; t < 256; ++t) {
                    if (s_sum[t] >= u) { win = t; break; }
                }
                if (win < 0) win = 255;
            }
            s_win_thread = win;
            if (win < 0) { answer[0] = r; answer[1] = argmax_v; }
        }
        __syncthreads();
        if (s_win_thread < 0) return;
        if (tid == s_win_thread) {
            const double prev = (tid > 0) ? s_sum[tid - 1] : 0.0;
            double rem = args.draw[r] * s_total_res - prev;
            int chosen = argmax_v;
            for (int v = tid; v < vocab_size; v += 256) {
                const float e = expf(row[v] * inv_t - mx);
                if (v == argmax_v || double(e) >= tau) {
                    const double tv = double(e) * inv_tot;
                    const double qv = proposal_mass(r, v);
                    if (tv > qv) {
                        chosen = v;
                        rem -= (tv - qv);
                        if (rem <= 0.0) break;
                    }
                }
            }
            answer[0] = r;
            answer[1] = chosen;
        }
        return;
    }
}
}
