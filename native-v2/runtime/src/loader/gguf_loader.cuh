// Wizza Native Runtime — Core / Multi-Shard GGUF v2/v3 Model Loader
// Zero external dependencies (no llama.cpp, no Strata). Cross-platform Windows x64 & Linux x86-64.
// Supports arbitrary multi-shard GGUF files, strict tensor bounds validation, and host pread/mmap.
#pragma once

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace wizza {
namespace loader {

// GGML type block geometry (elements per block, bytes per block).
struct QuantGeom {
    int block_elems;
    int block_bytes;
    const char *name;
};

static inline QuantGeom quant_geom(int ty) {
    switch (ty) {
    case 0:   return {1, 4, "F32"};
    case 1:   return {1, 2, "F16"};
    case 2:   return {32, 18, "Q4_0"};
    case 3:   return {32, 20, "Q4_1"};
    case 6:   return {32, 22, "Q5_0"};
    case 7:   return {32, 24, "Q5_1"};
    case 8:   return {32, 34, "Q8_0"};
    case 9:   return {32, 36, "Q8_1"};
    case 10:  return {256, 84, "Q2_K"};
    case 11:  return {256, 110, "Q3_K"};
    case 12:  return {256, 144, "Q4_K"};
    case 13:  return {256, 176, "Q5_K"};
    case 14:  return {256, 210, "Q6_K"};
    case 15:  return {256, 292, "Q8_K"};
    case 16:  return {256, 66, "IQ2_XXS"};
    case 17:  return {256, 74, "IQ2_XS"};
    case 18:  return {256, 98, "IQ3_XXS"};
    case 19:  return {256, 50, "IQ1_S"};
    case 20:  return {32, 18, "IQ4_NL"};
    case 21:  return {256, 110, "IQ3_S"};
    case 22:  return {256, 82, "IQ2_S"};
    case 23:  return {256, 136, "IQ4_XS"};
    case 24:  return {1, 1, "I8"};
    case 25:  return {1, 2, "I16"};
    case 26:  return {1, 4, "I32"};
    case 27:  return {1, 8, "I64"};
    case 28:  return {1, 8, "F64"};
    case 29:  return {256, 56, "IQ1_M"};
    case 30:  return {1, 2, "BF16"};
    case 34:  return {256, 54, "TQ1_0"};
    case 35:  return {256, 66, "TQ2_0"};
    case 39:  return {32, 17, "MXFP4"};
    case 40:  return {64, 36, "NVFP4"};
    case 41:  return {128, 18, "Q1_0"};
    case 42:  return {64, 18, "Q2_0"};
    case 43:  return {1, 1, "F8_E4M3"};
    case 143: return {128, 28, "PTQ1_0"};
    default:  return {0, 0, "UNKNOWN"};
    }
}

static inline uint64_t row_bytes(int ty, uint64_t width) {
    QuantGeom g = quant_geom(ty);
    if (g.block_elems <= 0 || (width % static_cast<uint64_t>(g.block_elems)) != 0) return 0;
    return (width / static_cast<uint64_t>(g.block_elems)) * static_cast<uint64_t>(g.block_bytes);
}

struct MappedFile {
    std::string path;
    uint64_t size = 0;
    const uint8_t *mapped = nullptr;
#ifdef _WIN32
    HANDLE hfile = INVALID_HANDLE_VALUE;
    HANDLE hmap = nullptr;
#else
    int fd = -1;
#endif

    bool open_ro(const std::string &p, bool do_mmap = false) {
        close();
        path = p;
#ifdef _WIN32
        std::wstring wp;
        int wlen = MultiByteToWideChar(CP_UTF8, 0, p.c_str(), -1, nullptr, 0);
        if (wlen > 1) {
            wp.resize(static_cast<size_t>(wlen - 1));
            MultiByteToWideChar(CP_UTF8, 0, p.c_str(), -1, &wp[0], wlen);
            hfile = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        } else {
            hfile = CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        }
        if (hfile == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(hfile, &li) || li.QuadPart <= 0) { close(); return false; }
        size = static_cast<uint64_t>(li.QuadPart);
        if (do_mmap) {
            hmap = CreateFileMappingW(hfile, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (hmap) {
                mapped = static_cast<const uint8_t *>(MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0));
            }
        }
#else
        fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(); return false; }
        size = static_cast<uint64_t>(st.st_size);
        if (do_mmap) {
            void *m = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
            if (m != MAP_FAILED) mapped = static_cast<const uint8_t *>(m);
        }
#endif
        return true;
    }

    // Thread-safe positional read (no shared seek pointer!).
    bool pread_exact(uint64_t off, void *dst, size_t nbytes) const {
        if (off > size || static_cast<uint64_t>(nbytes) > size - off) return false;
        if (mapped) {
            memcpy(dst, mapped + off, nbytes);
            return true;
        }
        uint8_t *out = static_cast<uint8_t *>(dst);
        size_t done = 0;
        while (done < nbytes) {
            size_t chunk = std::min<size_t>(nbytes - done, 64u * 1024u * 1024u);
#ifdef _WIN32
            OVERLAPPED ov{};
            uint64_t cur = off + done;
            ov.Offset = static_cast<DWORD>(cur & 0xFFFFFFFFULL);
            ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
            DWORD got = 0;
            if (!ReadFile(hfile, out + done, static_cast<DWORD>(chunk), &got, &ov) || got == 0)
                return false;
            done += got;
#else
            ssize_t got = ::pread(fd, out + done, chunk, static_cast<off_t>(off + done));
            if (got <= 0) return false;
            done += static_cast<size_t>(got);
#endif
        }
        return true;
    }

    void close() {
#ifdef _WIN32
        if (mapped) { UnmapViewOfFile(mapped); mapped = nullptr; }
        if (hmap)   { CloseHandle(hmap); hmap = nullptr; }
        if (hfile != INVALID_HANDLE_VALUE) { CloseHandle(hfile); hfile = INVALID_HANDLE_VALUE; }
#else
        if (mapped) { munmap(const_cast<uint8_t *>(mapped), size); mapped = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
        size = 0;
    }

    ~MappedFile() { close(); }
    MappedFile() = default;
    MappedFile(const MappedFile &) = delete;
    MappedFile &operator=(const MappedFile &) = delete;
    MappedFile(MappedFile &&o) noexcept { *this = std::move(o); }
    MappedFile &operator=(MappedFile &&o) noexcept {
        if (this != &o) {
            close();
            path = std::move(o.path);
            size = o.size; o.size = 0;
            mapped = o.mapped; o.mapped = nullptr;
#ifdef _WIN32
            hfile = o.hfile; o.hfile = INVALID_HANDLE_VALUE;
            hmap = o.hmap; o.hmap = nullptr;
#else
            fd = o.fd; o.fd = -1;
#endif
        }
        return *this;
    }
};

struct TensorEntry {
    std::string name;
    int shard_idx = 0;
    int type_id = 0;
    int ndim = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint64_t abs_offset = 0; // absolute byte offset inside shard file
    uint64_t nbytes = 0;

    uint64_t nelements() const {
        uint64_t p = 1;
        for (int i = 0; i < ndim; ++i) p *= dims[i];
        return p;
    }
};

struct KvValue {
    uint32_t vtype = 0;
    int64_t  i64 = 0;
    uint64_t u64 = 0;
    double   f64 = 0.0;
    bool     bval = false;
    std::string sval;
    std::vector<int64_t>  i64_arr;
    std::vector<uint64_t> u64_arr;
    std::vector<bool>     bool_arr;
};

struct BufferedReader {
    const MappedFile &mf;
    uint64_t pos = 0;
    std::vector<uint8_t> buf;
    uint64_t buf_start = 0;
    size_t   buf_len = 0;

    explicit BufferedReader(const MappedFile &f) : mf(f), buf(1u << 20) {}

    bool read_bytes(void *dst, size_t n) {
        if (pos + n > mf.size) return false;
        if (pos >= buf_start && pos + n <= buf_start + buf_len) {
            memcpy(dst, buf.data() + (pos - buf_start), n);
            pos += n;
            return true;
        }
        if (n >= buf.size() / 2) {
            if (!mf.pread_exact(pos, dst, n)) return false;
            pos += n;
            return true;
        }
        buf_start = pos;
        buf_len = static_cast<size_t>(std::min<uint64_t>(buf.size(), mf.size - pos));
        if (!mf.pread_exact(buf_start, buf.data(), buf_len)) return false;
        memcpy(dst, buf.data(), n);
        pos += n;
        return true;
    }

    template <typename T>
    bool read_pod(T &v) { return read_bytes(&v, sizeof(T)); }

    bool skip(uint64_t n) {
        if (pos + n > mf.size) return false;
        pos += n;
        return true;
    }

    bool read_str(std::string &out, bool store = true) {
        uint64_t len = 0;
        if (!read_pod(len) || len > (64ULL << 20)) return false;
        if (!store) return skip(len);
        out.resize(static_cast<size_t>(len));
        return len == 0 ? true : read_bytes(&out[0], static_cast<size_t>(len));
    }
};

class GgufModel {
public:
    std::vector<MappedFile> shards;
    std::unordered_map<std::string, KvValue> kv;
    std::unordered_map<std::string, TensorEntry> tensors;
    std::vector<std::string> tensor_order;
    std::string last_error;

    static std::vector<std::string> resolve_shard_paths(const std::string &primary) {
        // Detect -00001-of-00002.gguf pattern
        const size_t n = primary.size();
        if (n > 20 && primary.substr(n - 5) == ".gguf") {
            size_t pos = n - 20;
            if (primary[pos] == '-' && primary.substr(pos + 6, 4) == "-of-") {
                bool ok = true;
                for (int i = 1; i <= 5; ++i) ok &= (primary[pos + i] >= '0' && primary[pos + i] <= '9');
                for (int i = 10; i <= 14; ++i) ok &= (primary[pos + i] >= '0' && primary[pos + i] <= '9');
                if (ok) {
                    int total = atoi(primary.substr(pos + 10, 5).c_str());
                    if (total >= 1 && total <= 99999) {
                        std::string prefix = primary.substr(0, pos);
                        std::vector<std::string> out;
                        for (int idx = 1; idx <= total; ++idx) {
                            char suffix[32];
                            snprintf(suffix, sizeof(suffix), "-%05d-of-%05d.gguf", idx, total);
                            out.push_back(prefix + suffix);
                        }
                        return out;
                    }
                }
            }
        }
        return {primary};
    }

    bool load(const std::string &primary_path, bool mmap_shards = false) {
        shards.clear();
        kv.clear();
        tensors.clear();
        tensor_order.clear();
        last_error.clear();

        auto paths = resolve_shard_paths(primary_path);
        shards.reserve(paths.size());
        for (size_t s = 0; s < paths.size(); ++s) {
            MappedFile mf;
            if (!mf.open_ro(paths[s], mmap_shards)) {
                last_error = "Cannot open GGUF shard: " + paths[s];
                return false;
            }
            shards.push_back(std::move(mf));
            if (!parse_shard(static_cast<int>(s), s == 0)) return false;
        }
        return true;
    }

    const TensorEntry *find(const std::string &name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    bool read_tensor(const TensorEntry &t, void *dst) const {
        if (t.shard_idx < 0 || static_cast<size_t>(t.shard_idx) >= shards.size()) return false;
        return shards[t.shard_idx].pread_exact(t.abs_offset, dst, static_cast<size_t>(t.nbytes));
    }

    bool read_tensor_slice(const TensorEntry &t, uint64_t rel_off, void *dst, size_t nbytes) const {
        if (t.shard_idx < 0 || static_cast<size_t>(t.shard_idx) >= shards.size()) return false;
        if (rel_off + nbytes > t.nbytes) return false;
        return shards[t.shard_idx].pread_exact(t.abs_offset + rel_off, dst, nbytes);
    }

    int64_t get_i64(const std::string &k, int64_t def = 0) const {
        auto it = kv.find(k);
        if (it == kv.end()) return def;
        if (it->second.vtype == 4 || it->second.vtype == 10 || it->second.vtype == 0 || it->second.vtype == 2)
            return static_cast<int64_t>(it->second.u64);
        return it->second.i64;
    }

    double get_f64(const std::string &k, double def = 0.0) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second.f64;
    }

    std::string get_str(const std::string &k, const std::string &def = "") const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second.sval;
    }

    const KvValue *get_kv(const std::string &k) const {
        auto it = kv.find(k);
        return it == kv.end() ? nullptr : &it->second;
    }

private:
    static size_t scalar_size(uint32_t vt) {
        switch (vt) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
        }
    }

    bool parse_kv_value(BufferedReader &br, uint32_t vt, KvValue &v, bool keep_arrays) {
        v.vtype = vt;
        switch (vt) {
        case 0: { uint8_t x;  if (!br.read_pod(x)) return false; v.u64 = x; v.i64 = x; return true; }
        case 1: { int8_t x;   if (!br.read_pod(x)) return false; v.i64 = x; return true; }
        case 2: { uint16_t x; if (!br.read_pod(x)) return false; v.u64 = x; v.i64 = x; return true; }
        case 3: { int16_t x;  if (!br.read_pod(x)) return false; v.i64 = x; return true; }
        case 4: { uint32_t x; if (!br.read_pod(x)) return false; v.u64 = x; v.i64 = x; return true; }
        case 5: { int32_t x;  if (!br.read_pod(x)) return false; v.i64 = x; return true; }
        case 6: { float x;    if (!br.read_pod(x)) return false; v.f64 = x; return true; }
        case 7: { uint8_t x;  if (!br.read_pod(x)) return false; v.bval = (x != 0); v.i64 = x; return true; }
        case 8: { return br.read_str(v.sval, true); }
        case 10: { uint64_t x; if (!br.read_pod(x)) return false; v.u64 = x; v.i64 = static_cast<int64_t>(x); return true; }
        case 11: { int64_t x;  if (!br.read_pod(x)) return false; v.i64 = x; v.u64 = static_cast<uint64_t>(x); return true; }
        case 12: { double x;   if (!br.read_pod(x)) return false; v.f64 = x; return true; }
        case 9: {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!br.read_pod(et) || !br.read_pod(cnt)) return false;
            if (!keep_arrays || cnt > 4096) {
                size_t sz = scalar_size(et);
                if (sz > 0) return br.skip(sz * cnt);
                for (uint64_t i = 0; i < cnt; ++i) {
                    KvValue dummy;
                    if (!parse_kv_value(br, et, dummy, false)) return false;
                }
                return true;
            }
            for (uint64_t i = 0; i < cnt; ++i) {
                KvValue elem;
                if (!parse_kv_value(br, et, elem, false)) return false;
                if (et == 7) v.bool_arr.push_back(elem.bval);
                else if (et == 4 || et == 10 || et == 0 || et == 2) {
                    v.u64_arr.push_back(elem.u64);
                    v.i64_arr.push_back(static_cast<int64_t>(elem.u64));
                } else {
                    v.i64_arr.push_back(elem.i64);
                    v.u64_arr.push_back(static_cast<uint64_t>(elem.i64));
                }
            }
            return true;
        }
        default: return false;
        }
    }

    bool parse_shard(int shard_idx, bool load_kv) {
        const MappedFile &mf = shards[shard_idx];
        BufferedReader br(mf);
        char magic[4] = {};
        uint32_t ver = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!br.read_bytes(magic, 4) || memcmp(magic, "GGUF", 4) != 0) {
            last_error = "Bad GGUF magic in " + mf.path;
            return false;
        }
        if (!br.read_pod(ver) || (ver != 2 && ver != 3) ||
            !br.read_pod(n_tensors) || !br.read_pod(n_kv)) {
            last_error = "Corrupt GGUF header in " + mf.path;
            return false;
        }
        uint64_t align = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t vt = 0;
            if (!br.read_str(key, true) || !br.read_pod(vt)) {
                last_error = "Corrupt KV entry in " + mf.path;
                return false;
            }
            bool keep_arr = load_kv && (key.rfind("tokenizer.", 0) != 0);
            KvValue val;
            if (!parse_kv_value(br, vt, val, keep_arr)) {
                last_error = "Failed parsing KV '" + key + "' in " + mf.path;
                return false;
            }
            if (key == "general.alignment" && val.u64 > 0) align = val.u64;
            if (load_kv && key.rfind("tokenizer.ggml.tokens", 0) != 0 &&
                key.rfind("tokenizer.ggml.merges", 0) != 0 &&
                key.rfind("tokenizer.ggml.token_type", 0) != 0) {
                kv[key] = std::move(val);
            }
        }

        std::vector<TensorEntry> local;
        local.reserve(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorEntry te;
            te.shard_idx = shard_idx;
            uint32_t nd = 0, tt = 0;
            uint64_t rel_off = 0;
            if (!br.read_str(te.name, true) || !br.read_pod(nd) || nd == 0 || nd > 4) {
                last_error = "Invalid tensor header in " + mf.path;
                return false;
            }
            te.ndim = static_cast<int>(nd);
            for (uint32_t d = 0; d < nd; ++d) {
                if (!br.read_pod(te.dims[d])) return false;
            }
            if (!br.read_pod(tt) || !br.read_pod(rel_off)) return false;
            te.type_id = static_cast<int>(tt);
            te.abs_offset = rel_off; // temporary relative offset
            uint64_t rb = row_bytes(te.type_id, te.dims[0]);
            if (rb == 0) {
                last_error = "Unsupported GGML type " + std::to_string(te.type_id) + " on " + te.name;
                return false;
            }
            uint64_t rows = 1;
            for (int d = 1; d < te.ndim; ++d) rows *= te.dims[d];
            te.nbytes = rb * rows;
            local.push_back(std::move(te));
        }

        uint64_t data_start = (br.pos + align - 1ULL) & ~(align - 1ULL);
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        spans.reserve(local.size());
        for (auto &te : local) {
            if (te.abs_offset > UINT64_MAX - data_start) {
                last_error = "Offset overflow on tensor '" + te.name + "' in " + mf.path;
                return false;
            }
            te.abs_offset += data_start;
            if (te.abs_offset > mf.size || te.nbytes > mf.size - te.abs_offset) {
                last_error = "Truncated tensor '" + te.name + "' in " + mf.path;
                return false;
            }
            if (te.nbytes > 0) spans.emplace_back(te.abs_offset, te.abs_offset + te.nbytes);
        }
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1; i < spans.size(); ++i) {
            if (spans[i].first < spans[i - 1].second) {
                last_error = "Overlapping tensor spans in " + mf.path;
                return false;
            }
        }
        for (auto &te : local) {
            if (tensors.find(te.name) != tensors.end()) {
                last_error = "Duplicate tensor '" + te.name + "'";
                return false;
            }
            tensor_order.push_back(te.name);
            tensors[te.name] = std::move(te);
        }
        return true;
    }
};

} // namespace loader
} // namespace wizza
