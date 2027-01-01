#pragma once
#include <vector>
#include "qwen4_context_rows.cuh"
#include "qwen4_confidence.hpp"
#include "../runtime/src/kernels/wizza_quants.cuh"

namespace wizza::qwen4 {

// These are the dimensions of the rank-256 Q4_0 selector in both shipped
// DF2P packs. The target model's quantization is independent of these rows.
struct SelectorResult {
    float scores[7][16];
    int ids[7][16];
    int winner[7];
    int token[7];
};

__global__ void k_df2_select_q4(const uint8_t *pred, const uint8_t *succ,
        int vocab, int anchor, int rows, const int *ids, const float *logits,
        const int *subset, int subset_size, const float *hidden, SelectorResult *out, const uint8_t *first=nullptr) {
    // One CTA walks the conditional chain. Every thread loads one predecessor
    // element, then works on one 16-element stripe of one of 16 successors.
    constexpr int row_bytes = 8 * 18;
    const int t = threadIdx.x, k = t / 16, x = t % 16;
    __shared__ int previous, candidate[16];
    __shared__ float query[256], products[256][16], score[16];
    if (!t) previous = anchor;
    __syncthreads();
    for (int m = 0; m < rows; ++m) {
        if (t < 16) {
            int id = ids[m * 64 + t];
            candidate[t] = subset && unsigned(id) < unsigned(subset_size) ? subset[id] : id;
        }
        float p = 0.f;
        if (first && m==0 || unsigned(previous) < unsigned(first ? subset_size : vocab))
            p = quant::dev_coeff(2, ((first && m==0) ? first : pred + size_t(previous) * row_bytes) + (t >> 5) * 18, t & 31, 32);
        query[t] = __fmul_rn(hidden[m * 256 + t], p);
        __syncthreads();

        // Interleave candidates by column so the final reduction reads
        // contiguous words. Maintain the host's FP32 dot-product order.
        const int id = first ? ids[m*64+k] : candidate[k];
        const uint8_t *base = succ + size_t(unsigned(id) < unsigned(first ? subset_size : vocab) ? id : 0) * row_bytes;
        #pragma unroll
        for (int group = 0; group < 8; ++group) {
            const uint8_t *b = base + group * 18;
            const float scale = quant::d_half_at(b);
            const unsigned packed = b[2 + x];
            const int i = 32 * group + x;
            products[i][k] = __fmul_rn(query[i], scale * (int(packed & 15) - 8));
            products[i + 16][k] = __fmul_rn(query[i + 16], scale * (int(packed >> 4) - 8));
        }
        __syncthreads();
        if (t < 16) {
            float sum = 0.f;
            if (unsigned(candidate[t]) < unsigned(vocab)) {
                #pragma unroll 32
                for (int i = 0; i < 256; ++i)
                    sum = __fadd_rn(sum, products[i][t]);
            }
            const float v = __fadd_rn(logits[m * 64 + t], sum);
            score[t] = v;
            out->scores[m][t] = v;
            out->ids[m][t] = candidate[t];
        }
        __syncthreads();
        if (!t) {
            float best = -1.e30f;
            int picked = 0;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (score[j] > best) { best = score[j]; picked = j; }
            }
            previous = first ? ids[m*64+picked] : candidate[picked];
            out->winner[m] = picked;
            out->token[m] = candidate[picked];
        }
        __syncthreads();
    }
}

struct DeviceSelector {
    ContextRows bank;
    uint8_t *tables = nullptr;
    SelectorResult *output = nullptr, *host = nullptr;
    int vocab = 0;
    int packed = 0;
    const uint8_t *source = nullptr;
    uint8_t *first=nullptr;

    void release() {
        bank.release();
        if (tables) cudaFree(tables);
        if (host) cudaFreeHost(host);
        tables = nullptr;
        host = output = nullptr;
        vocab = packed = 0;
    }

    bool reserve(const uint8_t *pred, const uint8_t *succ, int count, const std::vector<int> *ids=nullptr) {
        if (tables) return true;
        if (count <= 0) return false;
        std::vector<uint8_t> rows;
        packed=0;
        source=pred;
        if(ids && !ids->empty() && ids->size()<size_t(count)) {
            packed=int(ids->size());
            const char *extra=getenv("WIZZA_Q4_CONTEXT_ROWS");
            const char *graph=getenv("WIZZA_Q4_DRAFT_GRAPH");
            if((!extra || atoi(extra)) && (!graph || atoi(graph)) && !getenv("WIZZA_DF2_NO_SEL") &&
               bank.init(*ids,count,pred,succ)) packed+=ContextRows::capacity;
            rows.resize(size_t(packed)*288);
            for(int i=0;i<int(ids->size());++i) {
                int id=(*ids)[i];
                if(unsigned(id)>=unsigned(count)) {release(); return false;}
                memcpy(rows.data()+size_t(i)*144,pred+size_t(id)*144,144);
                memcpy(rows.data()+size_t(i+packed)*144,succ+size_t(id)*144,144);
            }
            pred=rows.data(); succ=pred+size_t(packed)*144;
        }
        const size_t bytes = size_t(packed?packed:count)*144;
        size_t available = 0, total = 0;
        if (cudaMemGetInfo(&available, &total) != cudaSuccess ||
            available < 2 * bytes + sizeof(SelectorResult) + (size_t(192) << 20)) { release(); packed=0; return false; }
        if (cudaMalloc(&tables, 2 * bytes + sizeof(SelectorResult)+144) != cudaSuccess ||
            cudaMallocHost(&host, sizeof(SelectorResult)+144) != cudaSuccess ||
            cudaMemcpy(tables, pred, bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(tables + bytes, succ, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            release();
            cudaGetLastError();
            return false;
        }
        output = reinterpret_cast<SelectorResult *>(tables + 2 * bytes);
        vocab = count; first=tables+2*bytes+sizeof(SelectorResult);
        return true;
    }

    // Zero asks for the host selector, negative indicates a CUDA error.
    bool stage_anchor(int anchor,cudaStream_t stream) const {
        if(!packed || unsigned(anchor)>=unsigned(vocab)) return false;
        auto *row=reinterpret_cast<uint8_t *>(host+1);
        memcpy(row,source+size_t(anchor)*144,144);
        return cudaMemcpyAsync(first,row,144,cudaMemcpyHostToDevice,stream)==cudaSuccess;
    }
    void enqueue(int rows,const int *ids,const float *logits,const int *subset,
                 const float *hidden,cudaStream_t st) const {
        k_df2_select_q4<<<1,256,0,st>>>(tables,tables+size_t(packed)*144,vocab,0,
            rows,ids,logits,subset,packed,hidden,output,first);
        cudaMemcpyAsync(host,output,sizeof(SelectorResult),cudaMemcpyDeviceToHost,st);
    }
    int select(int anchor, int rows, const int *ids, const float *logits,
               const int *subset, int subset_size, const float *hidden,
               int *tokens, float minimum, cudaStream_t stream) const {
        if (!tables || rows < 1 || rows > 7) return 0;
        if(packed) {
            if(!subset || packed!=subset_size || !stage_anchor(anchor,stream)) return 0;
            enqueue(rows,ids,logits,subset,hidden,stream);
            return finish(rows,tokens,minimum,stream);
        }
        k_df2_select_q4<<<1,256,0,stream>>>(tables, tables + size_t(vocab) * 144, vocab, anchor,
            rows, ids, logits, subset, subset_size, hidden, output);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(host, output, sizeof(SelectorResult), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return -1;
        return finish(rows,tokens,minimum,stream);
    }
    int finish(int rows,int *tokens,float minimum,cudaStream_t stream) const {
        if (
            cudaStreamSynchronize(stream) != cudaSuccess) return -1;
        // Reuse the original scheduler and std::exp, including its behavior
        // at a confidence boundary. No candidate ranking or table reads on CPU.
        DraftConfidence confidence;
        for (int m = 0; m < rows; ++m) {
            const int w = host->winner[m];
            tokens[m] = host->token[m];
            if (!confidence.retain(host->scores[m], 16, host->scores[m][w], minimum))
                return m == 0 ? 1 : m;
        }
        return rows;
    }
};

} // namespace wizza::qwen4
