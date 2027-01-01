// Wizza Native Runtime — 2 MiB Large-Page / Chunked / Shared Pinned Host Arena
// Clean-room Wizza implementation (Windows x64 & Linux x86-64/ARM64).
// Zero Strata, zero llama.cpp. Strictly KERNEL32.DLL-only static imports on Windows.
//
// Features:
//   - Windows: 2 MiB MEM_LARGE_PAGES reservation, falling back to chunked large-page
//     slabs or standard VirtualAlloc (PAGE_READWRITE). Optional named shared section
//     via CreateFileMappingW ("WZARENA1" header + pack hash) for multi-process replicas.
//   - Linux: MAP_HUGE_2MB reservation, falling back to mmap + MADV_HUGEPAGE with
//     /proc/meminfo MemAvailable, cgroup v2 memory.max, and /proc/buddyinfo checks.
//     Optional POSIX /dev/shm shared arena.
//   - Optional cudaHostRegister helper (safe rollback if driver/WDDM refuses pinning).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(WIZZA_HAVE_CUDA_RUNTIME)
#include <cuda_runtime.h>
#define WIZZA_ARENA_CUDA 1
#else
#define WIZZA_ARENA_CUDA 0
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifndef MAP_HUGE_2MB
#define MAP_HUGE_2MB (21 << 26)
#endif
#endif

namespace wizza::mem {

enum class ArenaBacking : uint8_t {
    None = 0,
    LargePages2M = 1,
    TransparentHuge = 2,
    RegularPages = 3,
    SharedMapping = 4,
};

struct SharedArenaHeader {
    char magic[8];        // "WZARENA1"
    uint32_t version;     // 1
    uint32_t header_bytes;// 4096
    uint64_t arena_bytes;
    uint64_t pack_hash;
    uint64_t reserved[4];
};
static_assert(sizeof(SharedArenaHeader) <= 4096, "SharedArenaHeader must fit in one 4 KiB page");

inline uint64_t host_available_ram_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return ~uint64_t{0};
    return uint64_t(std::min<DWORDLONG>(ms.ullAvailPhys, ms.ullAvailPageFile));
#elif defined(__linux__)
    uint64_t room = ~uint64_t{0};
    if (std::FILE *f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                room = uint64_t(kb) * 1024ull;
                break;
            }
        }
        std::fclose(f);
    }
    std::string cg;
    if (std::FILE *f = std::fopen("/proc/self/cgroup", "r")) {
        char line[512];
        while (std::fgets(line, sizeof(line), f)) {
            if (std::strncmp(line, "0::", 3) == 0) {
                cg = line + 3;
                break;
            }
        }
        std::fclose(f);
    }
    while (!cg.empty() && (cg.back() == '\n' || cg.back() == '\r')) cg.pop_back();
    if (!cg.empty()) {
        unsigned long long lim = 0, cur = 0;
        bool has_lim = false;
        if (std::FILE *f = std::fopen(("/sys/fs/cgroup" + cg + "/memory.max").c_str(), "r")) {
            has_lim = (std::fscanf(f, "%llu", &lim) == 1);
            std::fclose(f);
        }
        if (has_lim) {
            if (std::FILE *f = std::fopen(("/sys/fs/cgroup" + cg + "/memory.current").c_str(), "r")) {
                if (std::fscanf(f, "%llu", &cur) != 1) cur = 0;
                std::fclose(f);
            }
            const uint64_t cg_room = (lim > cur) ? uint64_t(lim - cur) : 0ull;
            room = std::min(room, cg_room);
        }
    }
    return room;
#else
    return ~uint64_t{0};
#endif
}

inline uint64_t host_free_huge_2m_bytes() {
#ifdef __linux__
    uint64_t total = 0;
    if (std::FILE *f = std::fopen("/proc/buddyinfo", "r")) {
        char line[512];
        while (std::fgets(line, sizeof(line), f)) {
            const char *z = std::strstr(line, "zone");
            if (!z) continue;
            const char *q = z + 4;
            while (*q == ' ') ++q;
            while (*q != '\0' && *q != ' ') ++q;
            unsigned long long c[11] = {};
            int n = 0;
            for (; n < 11; ++n) {
                char *end = nullptr;
                const unsigned long long v = std::strtoull(q, &end, 10);
                if (end == q) break;
                c[n] = v;
                q = end;
            }
            for (int o = 9; o < n; ++o) total += uint64_t(c[o]) * (4096ull << o);
        }
        std::fclose(f);
    }
    return total;
#else
    return 0;
#endif
}

struct PinnedArena {
    static constexpr size_t kHeaderBytes = 4096;
    static constexpr size_t kHuge2M = size_t(2) << 20;

    uint8_t *data = nullptr;
    size_t size = 0;
    size_t requested = 0;
    ArenaBacking backing = ArenaBacking::None;
    bool large = false;
    bool cuda_registered = false;
    bool shared_created = false;

    PinnedArena() = default;
    PinnedArena(const PinnedArena &) = delete;
    PinnedArena &operator=(const PinnedArena &) = delete;
    PinnedArena(PinnedArena &&o) noexcept { *this = std::move(o); }
    PinnedArena &operator=(PinnedArena &&o) noexcept {
        if (this != &o) {
            release();
            data = o.data;
            size = o.size;
            requested = o.requested;
            backing = o.backing;
            large = o.large;
            cuda_registered = o.cuda_registered;
            shared_created = o.shared_created;
            map_base_ = o.map_base_;
            map_bytes_ = o.map_bytes_;
#ifdef _WIN32
            win_mapping_ = o.win_mapping_;
            o.win_mapping_ = nullptr;
#else
            shm_fd_ = o.shm_fd_;
            o.shm_fd_ = -1;
#endif
            o.data = nullptr;
            o.size = o.requested = o.map_bytes_ = 0;
            o.map_base_ = nullptr;
            o.backing = ArenaBacking::None;
            o.large = o.cuda_registered = o.shared_created = false;
        }
        return *this;
    }
    ~PinnedArena() { release(); }

    static const char *backing_name(ArenaBacking b) {
        switch (b) {
            case ArenaBacking::LargePages2M: return "large-pages-2m";
            case ArenaBacking::TransparentHuge: return "thp-2m";
            case ArenaBacking::RegularPages: return "regular-pages";
            case ArenaBacking::SharedMapping: return "shared-arena";
            default: return "none";
        }
    }

    // Reserve `n` bytes with 2 MiB large pages first, falling back to regular/THP pages
    // when `allow_regular` is true. Never modifies OS privileges.
    bool allocate(size_t n, bool allow_regular = true) {
        release();
        if (n == 0) return false;
        requested = n;
#ifdef _WIN32
        const size_t page = GetLargePageMinimum();
        if (page != 0 && n <= SIZE_MAX - page) {
            const size_t rounded = (n + page - 1u) / page * page;
            void *p = VirtualAlloc(nullptr, rounded, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
            if (p) {
                data = static_cast<uint8_t *>(p);
                size = rounded;
                backing = ArenaBacking::LargePages2M;
                large = true;
                return true;
            }
        }
        if (allow_regular) {
            void *p = VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            if (p) {
                data = static_cast<uint8_t *>(p);
                size = n;
                backing = ArenaBacking::RegularPages;
                large = false;
                return true;
            }
        }
        return false;
#elif defined(__linux__)
        if (n <= SIZE_MAX - kHuge2M) {
            const size_t rounded = (n + kHuge2M - 1u) / kHuge2M * kHuge2M;
            const uint64_t avail_huge = host_free_huge_2m_bytes();
            if (avail_huge >= rounded) {
                void *p = mmap(nullptr, rounded, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB, -1, 0);
                if (p != MAP_FAILED) {
                    data = static_cast<uint8_t *>(p);
                    size = rounded;
                    map_base_ = p;
                    map_bytes_ = rounded;
                    backing = ArenaBacking::LargePages2M;
                    large = true;
                    return true;
                }
            }
        }
        if (allow_regular) {
            void *p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED) {
                data = static_cast<uint8_t *>(p);
                size = n;
                map_base_ = p;
                map_bytes_ = n;
#ifdef MADV_HUGEPAGE
                if (madvise(p, n, MADV_HUGEPAGE) == 0) {
                    backing = ArenaBacking::TransparentHuge;
                } else
#endif
                {
                    backing = ArenaBacking::RegularPages;
                }
                large = (backing == ArenaBacking::TransparentHuge);
                return true;
            }
        }
        return false;
#else
        if (!allow_regular) return false;
        void *p = std::malloc(n);
        if (!p) return false;
        data = static_cast<uint8_t *>(p);
        size = n;
        backing = ArenaBacking::RegularPages;
        return true;
#endif
    }

    // Open or create a named shared arena (Windows CreateFileMappingW / Linux shm/file).
    // Header at offset 0 carries magic "WZARENA1" and pack_hash to prevent cross-model aliasing.
    bool open_shared(const std::string &name, size_t arena_bytes, uint64_t pack_hash, std::string &err) {
        release();
        if (name.empty() || arena_bytes == 0 || pack_hash == 0) {
            err = "SharedArena requires non-empty name, size, and nonzero pack_hash";
            return false;
        }
        if (arena_bytes > SIZE_MAX - kHeaderBytes) {
            err = "SharedArena size overflow";
            return false;
        }
        const size_t total = arena_bytes + kHeaderBytes;
#ifdef _WIN32
        const std::string stripped = (name.rfind("win:", 0) == 0) ? name.substr(4) : name;
        std::wstring wname(stripped.begin(), stripped.end());
        HANDLE h = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, wname.c_str());
        bool created = false;
        if (!h) {
            const uint64_t room = host_available_ram_bytes();
            if (room != ~uint64_t{0} && uint64_t(total) + (2ull << 30) > room) {
                err = "Insufficient RAM+pagefile headroom for shared arena";
                return false;
            }
            h = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                                   DWORD(uint64_t(total) >> 32), DWORD(uint64_t(total) & 0xFFFFFFFFu),
                                   wname.c_str());
            if (!h) {
                err = "CreateFileMappingW failed";
                return false;
            }
            created = (GetLastError() != ERROR_ALREADY_EXISTS);
        }
        void *view = MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, total);
        if (!view) {
            CloseHandle(h);
            err = "MapViewOfFile failed";
            return false;
        }
        win_mapping_ = h;
        map_base_ = view;
        map_bytes_ = total;
#elif defined(__linux__)
        int fd = ::open(name.c_str(), O_RDWR | O_CREAT, 0600);
        if (fd < 0) {
            err = "open shared arena failed";
            return false;
        }
        struct stat st{};
        bool created = false;
        if (fstat(fd, &st) != 0) {
            ::close(fd);
            err = "fstat shared arena failed";
            return false;
        }
        if (uint64_t(st.st_size) == 0) {
            if (ftruncate(fd, off_t(total)) != 0) {
                ::close(fd);
                err = "ftruncate shared arena failed";
                return false;
            }
            created = true;
        } else if (uint64_t(st.st_size) < uint64_t(total)) {
            ::close(fd);
            err = "existing shared arena is smaller than requested";
            return false;
        }
        void *view = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (view == MAP_FAILED) {
            ::close(fd);
            err = "mmap shared arena failed";
            return false;
        }
        shm_fd_ = fd;
        map_base_ = view;
        map_bytes_ = total;
#else
        (void)total;
        err = "SharedArena unsupported on this platform";
        return false;
#endif
        auto *hdr = static_cast<SharedArenaHeader *>(map_base_);
        if (std::memcmp(hdr->magic, "WZARENA1", 8) == 0) {
            if (hdr->version != 1 || hdr->arena_bytes != uint64_t(arena_bytes) || hdr->pack_hash != pack_hash) {
                release();
                err = "SharedArena header mismatch (different pack or size)";
                return false;
            }
            shared_created = false;
        } else {
            std::memset(hdr, 0, sizeof(*hdr));
            std::memcpy(hdr->magic, "WZARENA1", 8);
            hdr->version = 1;
            hdr->header_bytes = uint32_t(kHeaderBytes);
            hdr->arena_bytes = uint64_t(arena_bytes);
            hdr->pack_hash = pack_hash;
            shared_created = created || true;
        }
        data = static_cast<uint8_t *>(map_base_) + kHeaderBytes;
        size = arena_bytes;
        requested = arena_bytes;
        backing = ArenaBacking::SharedMapping;
        large = false;
        return true;
    }

#if WIZZA_ARENA_CUDA
    bool register_cuda(unsigned flags = cudaHostRegisterDefault) {
        if (!data || !size) return false;
        if (cuda_registered) return true;
        if (cudaHostRegister(data, size, flags) == cudaSuccess) {
            cuda_registered = true;
            return true;
        }
        (void)cudaGetLastError();
        return false;
    }

    void unregister_cuda() {
        if (cuda_registered && data) {
            (void)cudaHostUnregister(data);
            (void)cudaGetLastError();
            cuda_registered = false;
        }
    }
#endif

    void release() {
#if WIZZA_ARENA_CUDA
        unregister_cuda();
#endif
        if (map_base_ || data) {
#ifdef _WIN32
            if (win_mapping_) {
                if (map_base_) UnmapViewOfFile(map_base_);
                CloseHandle(win_mapping_);
                win_mapping_ = nullptr;
            } else if (data) {
                VirtualFree(data, 0, MEM_RELEASE);
            }
#elif defined(__linux__)
            if (map_base_) munmap(map_base_, map_bytes_);
            if (shm_fd_ >= 0) {
                ::close(shm_fd_);
                shm_fd_ = -1;
            }
#else
            if (data) std::free(data);
#endif
        }
        data = nullptr;
        size = 0;
        requested = 0;
        map_base_ = nullptr;
        map_bytes_ = 0;
        backing = ArenaBacking::None;
        large = false;
        shared_created = false;
    }

private:
    void *map_base_ = nullptr;
    size_t map_bytes_ = 0;
#ifdef _WIN32
    HANDLE win_mapping_ = nullptr;
#else
    int shm_fd_ = -1;
#endif
};

} // namespace wizza::mem
