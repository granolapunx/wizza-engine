// Wizza Native Qwen4 / Flash Next Engine — Descriptor-Driven Model Config & Host PLE Reader
// 100% Wizza-authored from public HuggingFace Apache-2.0 qwen4_exp specification & GGUF metadata.
// Supports BOTH Qwen4-35B-A3B (40L, H=2048, 256E/top-8, fused projections) AND
// Qwen3.8-Flash-Next (48L, H=2560, 512E/top-10, split projections) dynamically from GGUF!
// Zero Strata, zero llama.cpp.
#pragma once

#include "../runtime/src/kernels/wizza_quants.cuh"
#include "../runtime/src/loader/gguf_loader.cuh"

#include <stdint.h>
#include <string.h>
#include <string>
#include <vector>

namespace wizza {
namespace qwen4 {

struct TensorSlice {
    int      shard_idx = -1;
    int      type_id = -1;
    uint64_t abs_offset = 0;
    uint64_t nbytes = 0;
    int      cols = 0; // dim0 (input width K)
    int      rows = 0; // dim1 (output rows N)
    int      n_exp = 1; // dim2 (for 3D expert tensors)
    bool     valid() const { return shard_idx >= 0 && type_id >= 0 && nbytes > 0; }
};

struct LayerDesc {
    bool is_gdn = true;
    bool has_ple = false;

    // Hyper-Connections (Attention & FFN)
    TensorSlice hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inject;
    TensorSlice hc_ffn_norm,  hc_ffn_down,  hc_ffn_up,  hc_ffn_inject;

    // PLE (only when has_ple == true, e.g. layer 1)
    TensorSlice ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;

    // Gated DeltaNet (when is_gdn == true)
    TensorSlice attn_qkv, attn_gate;
    TensorSlice ssm_beta, ssm_alpha, ssm_a, ssm_dt_bias, ssm_conv1d, ssm_norm, ssm_out;

    // Qwen Sparse Attention (when is_gdn == false)
    TensorSlice attn_q, attn_q_norm, attn_k, attn_k_norm, attn_v, attn_output;
    TensorSlice idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;

    // Sparse MoE + Shared Expert
    TensorSlice ffn_gate_inp;       // [H, n_experts]
    TensorSlice ffn_gate_inp_shexp; // [H]
    TensorSlice ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
    TensorSlice ffn_gate_exps,  ffn_up_exps,  ffn_down_exps;
};

struct ModelDesc {
    std::string arch;
    std::string name;
    int n_layers = 0;        // trunk layers (40 for Qwen4, 48 for Flash Next)
    int n_nextn = 0;
    int H = 0;               // embedding_length (2048 or 2560)
    int vocab_size = 0;      // 248320
    int max_ctx_model = 262144;

    // Hyper-Connections
    int hc_count = 4;        // 4
    int hc_lowrank = 256;    // 256 (Qwen4) or 320 (Flash Next)

    // GDN / SSM
    int ssm_conv_k = 4;      // 4
    int ssm_n_kh = 16;       // 16
    int ssm_head_d = 128;    // 128
    int ssm_n_vh = 32;       // 32 (Qwen4) or 48 (Flash Next)
    int ssm_inner = 4096;    // ssm_n_vh * ssm_head_d

    // QSA / Full Attention
    int full_attn_interval = 4;
    int attn_n_heads = 16;   // 16 (Qwen4) or 24 (Flash Next)
    int attn_n_kv = 2;       // 2
    int attn_head_d = 256;   // 256
    int rope_dim = 64;       // 64
    float rope_theta = 10000000.0f;
    float rms_eps = 1e-6f;

    // QSA Sparse Indexer
    int idx_n_heads = 4;     // 4
    int idx_head_d = 128;    // 128
    int idx_top_k = 2048;    // 2048
    int idx_compress = 4;    // 4

    // MoE
    int n_experts = 256;     // 256 (Qwen4) or 512 (Flash Next)
    int n_used = 8;          // 8 (Qwen4) or 10 (Flash Next)
    int moe_ffn = 512;       // 512 (Qwen4) or 640 (Flash Next)
    int sh_ffn = 512;        // 512 (Qwen4) or 640 (Flash Next)

    // PLE (Per-Layer N-Gram Embedding)
    bool has_ple = false;
    int ple_layer = -1;      // 1 (0-indexed)
    int ple_head_dim = 128;  // 128 (Qwen4) or 160 (Flash Next)
    int ple_conv_k = 4;      // 4
    int ple_ngram_size = 3;  // 3
    int ple_heads_per_ngram = 8; // 8 -> 16 total heads
    int64_t ple_eos_id = 248044;
    int64_t ple_image_id = 248056;
    std::vector<int64_t> ple_multipliers;
    std::vector<int64_t> ple_head_offsets;
    std::vector<int64_t> ple_head_vocab_sizes;
    TensorSlice ple_table;   // per_layer_token_embd.weight

    // Globals
    TensorSlice token_embd;
    TensorSlice output_hc_norm, output_hc_down, output_hc_up;
    TensorSlice output_weight;

    std::vector<LayerDesc> layers;
    int n_gdn_layers = 0;
    int n_qsa_layers = 0;
    std::vector<int> layer_to_gdn; // -1 if QSA
    std::vector<int> layer_to_qsa; // -1 if GDN

    static TensorSlice from_entry(const loader::TensorEntry *e) {
        TensorSlice s;
        if (!e) return s;
        s.shard_idx = e->shard_idx;
        s.type_id = e->type_id;
        s.abs_offset = e->abs_offset;
        s.nbytes = e->nbytes;
        s.cols = static_cast<int>(e->dims[0]);
        s.rows = (e->ndim >= 2) ? static_cast<int>(e->dims[1]) : 1;
        s.n_exp = (e->ndim >= 3) ? static_cast<int>(e->dims[2]) : 1;
        return s;
    }

    static bool split_rows(const loader::TensorEntry *e, int rows_a, int rows_b,
                           TensorSlice &a, TensorSlice &b) {
        if (!e || e->ndim != 2 || static_cast<int>(e->dims[1]) != rows_a + rows_b) return false;
        uint64_t rb = loader::row_bytes(e->type_id, e->dims[0]);
        if (rb == 0) return false;
        a = from_entry(e);
        a.rows = rows_a;
        a.nbytes = rb * static_cast<uint64_t>(rows_a);
        b = a;
        b.abs_offset = e->abs_offset + a.nbytes;
        b.rows = rows_b;
        b.nbytes = rb * static_cast<uint64_t>(rows_b);
        return (a.nbytes + b.nbytes) == e->nbytes;
    }

    bool parse(const loader::GgufModel &gm, std::string &err) {
        arch = gm.get_str("general.architecture");
        name = gm.get_str("general.name", "qwen4exp");
        if (arch != "qwen4exp") {
            err = "Expected architecture 'qwen4exp', got '" + arch + "'";
            return false;
        }
        int total_blocks = static_cast<int>(gm.get_i64("qwen4exp.block_count", 0));
        n_nextn = static_cast<int>(gm.get_i64("qwen4exp.nextn_predict_layers", 0));
        n_layers = total_blocks - n_nextn;
        if (n_layers <= 0) { err = "Invalid qwen4exp.block_count"; return false; }

        H = static_cast<int>(gm.get_i64("qwen4exp.embedding_length", 0));
        max_ctx_model = static_cast<int>(gm.get_i64("qwen4exp.context_length", 262144));
        hc_count = static_cast<int>(gm.get_i64("qwen4exp.hyper_connection.count", 4));
        hc_lowrank = static_cast<int>(gm.get_i64("qwen4exp.hyper_connection.low_rank", 256));

        ssm_conv_k = static_cast<int>(gm.get_i64("qwen4exp.ssm.conv_kernel", 4));
        ssm_n_kh = static_cast<int>(gm.get_i64("qwen4exp.ssm.group_count", 16));
        ssm_head_d = static_cast<int>(gm.get_i64("qwen4exp.ssm.state_size", 128));
        ssm_n_vh = static_cast<int>(gm.get_i64("qwen4exp.ssm.time_step_rank", 32));
        ssm_inner = static_cast<int>(gm.get_i64("qwen4exp.ssm.inner_size", ssm_n_vh * ssm_head_d));

        full_attn_interval = static_cast<int>(gm.get_i64("qwen4exp.full_attention_interval", 4));
        attn_n_heads = static_cast<int>(gm.get_i64("qwen4exp.attention.head_count", 16));
        attn_n_kv = static_cast<int>(gm.get_i64("qwen4exp.attention.head_count_kv", 2));
        attn_head_d = static_cast<int>(gm.get_i64("qwen4exp.attention.key_length", 256));
        rope_dim = static_cast<int>(gm.get_i64("qwen4exp.rope.dimension_count", 64));
        rope_theta = static_cast<float>(gm.get_f64("qwen4exp.rope.freq_base", 10000000.0));
        rms_eps = static_cast<float>(gm.get_f64("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6));

        idx_n_heads = static_cast<int>(gm.get_i64("qwen4exp.attention.indexer.head_count", 4));
        idx_head_d = static_cast<int>(gm.get_i64("qwen4exp.attention.indexer.key_length", 128));
        idx_top_k = static_cast<int>(gm.get_i64("qwen4exp.attention.indexer.top_k", 2048));
        idx_compress = 4;
        if (const auto *cr = gm.get_kv("qwen4exp.attention.compress_ratios")) {
            for (int64_t v : cr->i64_arr) {
                if (v > 0) { idx_compress = static_cast<int>(v); break; }
            }
        }

        n_experts = static_cast<int>(gm.get_i64("qwen4exp.expert_count", 256));
        n_used = static_cast<int>(gm.get_i64("qwen4exp.expert_used_count", 8));
        moe_ffn = static_cast<int>(gm.get_i64("qwen4exp.expert_feed_forward_length", 512));
        sh_ffn = static_cast<int>(gm.get_i64("qwen4exp.expert_shared_feed_forward_length", moe_ffn));

        // Globals
        token_embd = from_entry(gm.find("token_embd.weight"));
        output_hc_norm = from_entry(gm.find("output_hc_norm.weight"));
        output_hc_down = from_entry(gm.find("output_hc_down.weight"));
        output_hc_up = from_entry(gm.find("output_hc_up.weight"));
        output_weight = from_entry(gm.find("output.weight"));
        if (!token_embd.valid() || !output_weight.valid() || !output_hc_norm.valid() ||
            !output_hc_down.valid() || !output_hc_up.valid()) {
            err = "Missing global qwen4exp tensors (token_embd/output/output_hc_*)";
            return false;
        }
        vocab_size = token_embd.rows;

        // PLE metadata
        ple_table = from_entry(gm.find("per_layer_token_embd.weight"));
        if (const auto *pl = gm.get_kv("qwen4exp.ple.layers")) {
            if (!pl->i64_arr.empty() && ple_table.valid()) {
                has_ple = true;
                ple_layer = static_cast<int>(pl->i64_arr[0]);
                ple_head_dim = static_cast<int>(gm.get_i64("qwen4exp.embedding_length_per_layer_input", H / 16));
                ple_conv_k = static_cast<int>(gm.get_i64("qwen4exp.ple.conv_kernel", 4));
                ple_ngram_size = static_cast<int>(gm.get_i64("qwen4exp.ple.ngram_size", 3));
                ple_heads_per_ngram = static_cast<int>(gm.get_i64("qwen4exp.ple.heads_per_ngram", 8));
                ple_eos_id = gm.get_i64("qwen4exp.ple.eos_token_id", 248044);
                ple_image_id = gm.get_i64("qwen4exp.ple.image_token_id", 248056);
                if (const auto *m = gm.get_kv("qwen4exp.ple.layer_multipliers")) ple_multipliers = m->i64_arr;
                if (const auto *o = gm.get_kv("qwen4exp.ple.head_offsets"))      ple_head_offsets = o->i64_arr;
                if (const auto *v = gm.get_kv("qwen4exp.ple.head_vocab_sizes"))  ple_head_vocab_sizes = v->i64_arr;
            }
        }

        const auto *rec_kv = gm.get_kv("qwen4exp.attention.recurrent_layers");

        layers.resize(n_layers);
        layer_to_gdn.assign(n_layers, -1);
        layer_to_qsa.assign(n_layers, -1);
        n_gdn_layers = 0;
        n_qsa_layers = 0;

        for (int l = 0; l < n_layers; ++l) {
            LayerDesc &L = layers[l];
            std::string p = "blk." + std::to_string(l) + ".";
            if (rec_kv && l < static_cast<int>(rec_kv->bool_arr.size())) {
                L.is_gdn = rec_kv->bool_arr[l];
            } else {
                L.is_gdn = (((l + 1) % full_attn_interval) != 0);
            }
            if (L.is_gdn) layer_to_gdn[l] = n_gdn_layers++;
            else          layer_to_qsa[l] = n_qsa_layers++;

            // Hyper-Connections (fused Qwen4 OR split Flash Next)
            L.hc_attn_norm = from_entry(gm.find(p + "hc_attn_norm.weight"));
            L.hc_attn_up   = from_entry(gm.find(p + "hc_attn_up.weight"));
            if (const auto *f = gm.find(p + "hc_attn_down_inject.weight")) {
                if (!split_rows(f, hc_lowrank, hc_count, L.hc_attn_down, L.hc_attn_inject)) {
                    err = "Bad fused " + p + "hc_attn_down_inject.weight"; return false;
                }
            } else {
                L.hc_attn_down   = from_entry(gm.find(p + "hc_attn_down.weight"));
                L.hc_attn_inject = from_entry(gm.find(p + "hc_attn_inject.weight"));
            }

            L.hc_ffn_norm = from_entry(gm.find(p + "hc_ffn_norm.weight"));
            L.hc_ffn_up   = from_entry(gm.find(p + "hc_ffn_up.weight"));
            if (const auto *f = gm.find(p + "hc_ffn_down_inject.weight")) {
                if (!split_rows(f, hc_lowrank, hc_count, L.hc_ffn_down, L.hc_ffn_inject)) {
                    err = "Bad fused " + p + "hc_ffn_down_inject.weight"; return false;
                }
            } else {
                L.hc_ffn_down   = from_entry(gm.find(p + "hc_ffn_down.weight"));
                L.hc_ffn_inject = from_entry(gm.find(p + "hc_ffn_inject.weight"));
            }

            // PLE tensors
            if (has_ple && l == ple_layer) {
                L.has_ple = true;
                L.ple_key        = from_entry(gm.find(p + "ple_key.weight"));
                L.ple_value      = from_entry(gm.find(p + "ple_value.weight"));
                L.ple_norm_key   = from_entry(gm.find(p + "ple_norm_key.weight"));
                L.ple_norm_query = from_entry(gm.find(p + "ple_norm_query.weight"));
                L.ple_norm_conv  = from_entry(gm.find(p + "ple_norm_conv.weight"));
                L.ple_conv1d     = from_entry(gm.find(p + "ple_conv1d.weight"));
                if (!L.ple_key.valid() || !L.ple_value.valid() || !L.ple_conv1d.valid()) {
                    err = "Missing PLE tensors on layer " + std::to_string(l); return false;
                }
            }

            if (L.is_gdn) {
                const int conv_dim = 2 * ssm_n_kh * ssm_head_d + ssm_inner;
                if (const auto *f = gm.find(p + "attn_qkv_gate.weight")) {
                    if (!split_rows(f, conv_dim, ssm_inner, L.attn_qkv, L.attn_gate)) {
                        err = "Bad fused " + p + "attn_qkv_gate.weight"; return false;
                    }
                } else {
                    L.attn_qkv  = from_entry(gm.find(p + "attn_qkv.weight"));
                    L.attn_gate = from_entry(gm.find(p + "attn_gate.weight"));
                }
                if (const auto *f = gm.find(p + "ssm_beta_alpha.weight")) {
                    if (!split_rows(f, ssm_n_vh, ssm_n_vh, L.ssm_beta, L.ssm_alpha)) {
                        err = "Bad fused " + p + "ssm_beta_alpha.weight"; return false;
                    }
                } else {
                    L.ssm_beta  = from_entry(gm.find(p + "ssm_beta.weight"));
                    L.ssm_alpha = from_entry(gm.find(p + "ssm_alpha.weight"));
                }
                L.ssm_a       = from_entry(gm.find(p + "ssm_a"));
                L.ssm_dt_bias = from_entry(gm.find(p + "ssm_dt.bias"));
                L.ssm_conv1d  = from_entry(gm.find(p + "ssm_conv1d.weight"));
                L.ssm_norm    = from_entry(gm.find(p + "ssm_norm.weight"));
                L.ssm_out     = from_entry(gm.find(p + "ssm_out.weight"));
                if (!L.attn_qkv.valid() || !L.attn_gate.valid() || !L.ssm_out.valid() || !L.ssm_a.valid()) {
                    err = "Missing GDN tensors on layer " + std::to_string(l); return false;
                }
            } else {
                L.attn_q      = from_entry(gm.find(p + "attn_q.weight"));
                L.attn_q_norm = from_entry(gm.find(p + "attn_q_norm.weight"));
                L.attn_k      = from_entry(gm.find(p + "attn_k.weight"));
                L.attn_k_norm = from_entry(gm.find(p + "attn_k_norm.weight"));
                L.attn_v      = from_entry(gm.find(p + "attn_v.weight"));
                L.attn_output = from_entry(gm.find(p + "attn_output.weight"));
                L.idx_q_proj  = from_entry(gm.find(p + "indexer.q_proj.weight"));
                L.idx_k_proj  = from_entry(gm.find(p + "indexer.k_proj.weight"));
                L.idx_q_norm  = from_entry(gm.find(p + "indexer.q_norm.weight"));
                L.idx_k_norm  = from_entry(gm.find(p + "indexer.k_norm.weight"));
                if (!L.attn_q.valid() || !L.attn_k.valid() || !L.attn_v.valid() || !L.attn_output.valid()) {
                    err = "Missing QSA tensors on layer " + std::to_string(l); return false;
                }
            }

            // MoE + Shared Expert
            L.ffn_gate_inp       = from_entry(gm.find(p + "ffn_gate_inp.weight"));
            L.ffn_gate_inp_shexp = from_entry(gm.find(p + "ffn_gate_inp_shexp.weight"));
            L.ffn_gate_shexp     = from_entry(gm.find(p + "ffn_gate_shexp.weight"));
            L.ffn_up_shexp       = from_entry(gm.find(p + "ffn_up_shexp.weight"));
            L.ffn_down_shexp     = from_entry(gm.find(p + "ffn_down_shexp.weight"));
            L.ffn_gate_exps      = from_entry(gm.find(p + "ffn_gate_exps.weight"));
            L.ffn_up_exps        = from_entry(gm.find(p + "ffn_up_exps.weight"));
            L.ffn_down_exps      = from_entry(gm.find(p + "ffn_down_exps.weight"));
            if (!L.ffn_gate_inp.valid() || !L.ffn_gate_exps.valid() ||
                !L.ffn_up_exps.valid() || !L.ffn_down_exps.valid()) {
                err = "Missing MoE tensors on layer " + std::to_string(l); return false;
            }
        }
        return true;
    }

    // Exact PLE N-Gram lookup for one token (matches HF Qwen4ExpTextNGramEmbedding::_shift_right_ignore_eos).
    // `hist` holds the previous 2 token IDs `[tok_{t-2}, tok_{t-1}]` (initialized to `[ple_eos_id, ple_eos_id]`).
    // Updates `hist` in-place after computing 16 hashed rows into `out_emb[H]`.
    void ple_lookup_one(const loader::GgufModel &gm, int64_t tok, int64_t hist[2], float *out_emb) const {
        if (!has_ple) return;
        // Build effective window `[w0=tok_t, w1=tok_{t-1}, w2=tok_{t-2}]` respecting EOS segment boundaries!
        // Per HF `_shift_right_ignore_eos`:
        //   - shift 0: tok_t
        //   - shift 1: if tok_{t-1} == eos -> eos, else tok_{t-1}
        //   - shift 2: if tok_{t-1} == eos OR tok_{t-2} == eos -> eos, else tok_{t-2}
        int64_t w0 = tok;
        int64_t w1 = (hist[1] == ple_eos_id) ? ple_eos_id : hist[1];
        int64_t w2 = (hist[1] == ple_eos_id || hist[0] == ple_eos_id) ? ple_eos_id : hist[0];
        hist[0] = hist[1];
        hist[1] = tok;

        const uint64_t m0 = static_cast<uint64_t>(ple_multipliers[0]);
        const uint64_t m1 = static_cast<uint64_t>(ple_multipliers[1]);
        const uint64_t m2 = static_cast<uint64_t>(ple_multipliers[2]);
        const uint64_t mix2 = (static_cast<uint64_t>(w0) * m0) ^ (static_cast<uint64_t>(w1) * m1);
        const uint64_t mix3 = mix2 ^ (static_cast<uint64_t>(w2) * m2);

        const uint64_t rb = loader::row_bytes(ple_table.type_id, static_cast<uint64_t>(ple_head_dim));
        uint8_t raw_buf[512]; // max 160 * 4 = 640? Wait: IQ4_NL/Q4_1/Q8_0 <= 170B, BF16 <= 320B; use 1024B!
        uint8_t row_buf[1024];
        (void)raw_buf;

        const int total_heads = (ple_ngram_size - 1) * ple_heads_per_ngram;
        const auto &mf = gm.shards[ple_table.shard_idx];
        for (int h = 0; h < total_heads; ++h) {
            uint64_t key = (h < ple_heads_per_ngram) ? mix2 : mix3;
            uint64_t vsz = static_cast<uint64_t>(ple_head_vocab_sizes[h]);
            uint64_t off = static_cast<uint64_t>(ple_head_offsets[h]);
            uint64_t row = (key % vsz) + off;
            uint64_t file_off = ple_table.abs_offset + row * rb;
            mf.pread_exact(file_off, row_buf, static_cast<size_t>(rb));
            quant::host_dequant_row(ple_table.type_id, row_buf, out_emb + h * ple_head_dim, ple_head_dim);
        }
    }
};

} // namespace qwen4
} // namespace wizza
