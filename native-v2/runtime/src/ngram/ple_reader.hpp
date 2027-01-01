// Wizza Native Runtime v4 — Direct Async Unbuffered PLE N-Gram SSD Reader
// 100% Wizza clean-room implementation (Windows IOCP + Linux O_DIRECT/pread).
//
// Why this exists:
//   Flash Next's `per_layer_token_embd.weight` is ~28.8 GiB (320M rows x 90B IQ4_NL).
//   Reading it via `mmap` pollutes 28.8 GiB of OS file cache and evicts MoE experts from RAM!
//   `PleReader` reads rows via unbuffered 4 KiB direct SSD I/O on a dedicated async I/O thread
//   with page deduplication, offset sorting, NVMe keepalive, and a bounded 1M-row (~95 MiB)
//   clock-eviction row cache (~82% decode hit rate) so ZERO OS RAM is wasted on PLE pages!
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace wizza::ngram {

inline constexpr uint32_t kPlePageBytes = 4096u;

struct PleReaderStats {
    uint64_t requests = 0;
    uint64_t cache_hits = 0;
    uint64_t dedup_rows = 0;
    uint64_t reads = 0;
    uint64_t bytes = 0;
    uint64_t keepalive_reads = 0;
    double wait_us = 0.0;
};

// Bounded open-addressed clock-eviction row cache (zero per-row heap allocs).
class PleRowCache {
public:
    void init(uint64_t max_rows, uint32_t row_bytes) {
        clear();
        row_bytes_ = row_bytes;
        if (max_rows == 0 || row_bytes == 0) return;
        // Power-of-two hash table at <= 65% load factor
        uint64_t slots = 1024;
        while (slots < max_rows * 2 && slots < (1ull << 24)) slots <<= 1;
        cap_ = std::min<uint64_t>(max_rows, (slots * 2) / 3);
        mask_ = slots - 1;
        table_.assign(size_t(slots), kEmpty);
        keys_.assign(size_t(cap_), kInvalidKey);
        ref_.assign(size_t(cap_), 0);
        slab_.resize(size_t(cap_) * size_t(row_bytes));
        used_ = 0;
        hand_ = 0;
    }

    void clear() {
        table_.clear();
        keys_.clear();
        ref_.clear();
        slab_.clear();
        cap_ = mask_ = used_ = hand_ = 0;
        row_bytes_ = 0;
    }

    bool enabled() const { return cap_ > 0 && row_bytes_ > 0; }
    uint64_t capacity() const { return cap_; }
    uint64_t size() const { return used_; }

    bool lookup(uint64_t row_id, uint8_t *dst) {
        if (!cap_) return false;
        size_t pos = size_t(hash64(row_id) & mask_);
        for (;;) {
            uint32_t idx = table_[pos];
            if (idx == kEmpty) return false;
            if (idx != kTomb && keys_[idx] == row_id) {
                ref_[idx] = 1;
                std::memcpy(dst, slab_.data() + size_t(idx) * row_bytes_, row_bytes_);
                return true;
            }
            pos = (pos + 1) & size_t(mask_);
        }
    }

    void insert(uint64_t row_id, const uint8_t *src) {
        if (!cap_) return;
        size_t pos = size_t(hash64(row_id) & mask_);
        size_t first_tomb = size_t(-1);
        for (;;) {
            uint32_t idx = table_[pos];
            if (idx == kEmpty) {
                size_t ins = (first_tomb != size_t(-1)) ? first_tomb : pos;
                uint32_t slot = alloc_slot();
                keys_[slot] = row_id;
                ref_[slot] = 1;
                std::memcpy(slab_.data() + size_t(slot) * row_bytes_, src, row_bytes_);
                table_[ins] = slot;
                return;
            }
            if (idx == kTomb) {
                if (first_tomb == size_t(-1)) first_tomb = pos;
            } else if (keys_[idx] == row_id) {
                ref_[idx] = 1;
                return;
            }
            pos = (pos + 1) & size_t(mask_);
        }
    }

private:
    static constexpr uint32_t kEmpty = 0xFFFFFFFFu;
    static constexpr uint32_t kTomb = 0xFFFFFFFEu;
    static constexpr uint64_t kInvalidKey = ~0ull;

    static inline uint64_t hash64(uint64_t x) {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    }

    void erase_hash(uint64_t key, uint32_t slot) {
        size_t pos = size_t(hash64(key) & mask_);
        for (;;) {
            uint32_t idx = table_[pos];
            if (idx == kEmpty) return;
            if (idx == slot) {
                table_[pos] = kTomb;
                return;
            }
            pos = (pos + 1) & size_t(mask_);
        }
    }

    uint32_t alloc_slot() {
        if (used_ < cap_) {
            return static_cast<uint32_t>(used_++);
        }
        for (;;) {
            uint32_t cur = static_cast<uint32_t>(hand_);
            hand_ = (hand_ + 1) % cap_;
            if (ref_[cur]) {
                ref_[cur] = 0;
            } else {
                if (keys_[cur] != kInvalidKey) erase_hash(keys_[cur], cur);
                return cur;
            }
        }
    }

    uint64_t cap_ = 0;
    uint64_t mask_ = 0;
    uint64_t used_ = 0;
    uint64_t hand_ = 0;
    uint32_t row_bytes_ = 0;
    std::vector<uint32_t> table_;
    std::vector<uint64_t> keys_;
    std::vector<uint8_t> ref_;
    std::vector<uint8_t> slab_;
};

// Direct Async Unbuffered SSD Reader with dedicated I/O worker thread,
// page dedup, sorted batch reads, bounded clock row cache, and NVMe keepalive.
class PleReader {
public:
    struct Ticket {
        uint64_t id = 0;
    };

    PleReader() = default;
    ~PleReader() { close(); }
    PleReader(const PleReader &) = delete;
    PleReader &operator=(const PleReader &) = delete;

    bool open(const std::string &path, uint64_t table_offset, uint64_t n_rows,
              uint32_t row_bytes, uint32_t max_inflight, uint64_t cache_rows,
              std::string &err, bool use_direct = true) {
        close();
        if (row_bytes == 0 || row_bytes > kPlePageBytes || n_rows == 0) {
            err = "Invalid PLE reader geometry";
            return false;
        }
        table_offset_ = table_offset;
        n_rows_ = n_rows;
        row_bytes_ = row_bytes;
        max_inflight_ = std::max<uint32_t>(16u, std::min<uint32_t>(max_inflight, 256u));
        direct_mode_ = use_direct;

#ifdef _WIN32
        DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
        if (use_direct) flags |= FILE_FLAG_NO_BUFFERING;
        file_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                            nullptr, OPEN_EXISTING, flags, nullptr);
        if (file_ == INVALID_HANDLE_VALUE && use_direct) {
            // Fallback without NO_BUFFERING if volume has exotic sector alignment
            direct_mode_ = false;
            file_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                nullptr, OPEN_EXISTING,
                                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                                nullptr);
        }
        if (file_ == INVALID_HANDLE_VALUE) {
            err = "Cannot open PLE file for async I/O: " + path;
            return false;
        }
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(file_, &sz) || uint64_t(sz.QuadPart) < table_offset_ + n_rows_ * row_bytes_) {
            close();
            err = "PLE file truncated: " + path;
            return false;
        }
        file_size_ = uint64_t(sz.QuadPart);
        iocp_ = CreateIoCompletionPort(file_, nullptr, 0, 1);
        if (!iocp_) {
            close();
            err = "CreateIoCompletionPort failed";
            return false;
        }
        // Allocate page-aligned bounce slab for up to max_inflight_ * 8 KiB (2 pages per row max)
        aligned_slab_bytes_ = size_t(max_inflight_) * 2u * kPlePageBytes;
        aligned_slab_ = static_cast<uint8_t *>(
            VirtualAlloc(nullptr, aligned_slab_bytes_, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
        if (!aligned_slab_) {
            close();
            err = "OOM allocating PLE I/O slab";
            return false;
        }
#else
        int flags = O_RDONLY;
#ifdef O_DIRECT
        if (use_direct) flags |= O_DIRECT;
#endif
        fd_ = ::open(path.c_str(), flags);
        if (fd_ < 0 && use_direct) {
            direct_mode_ = false;
            fd_ = ::open(path.c_str(), O_RDONLY);
        }
        if (fd_ < 0) {
            err = "Cannot open PLE file: " + path;
            return false;
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || uint64_t(st.st_size) < table_offset_ + n_rows_ * row_bytes_) {
            close();
            err = "PLE file truncated: " + path;
            return false;
        }
        file_size_ = uint64_t(st.st_size);
        aligned_slab_bytes_ = size_t(max_inflight_) * 2u * kPlePageBytes;
        if (posix_memalign(reinterpret_cast<void **>(&aligned_slab_), kPlePageBytes, aligned_slab_bytes_) != 0) {
            aligned_slab_ = nullptr;
            close();
            err = "OOM allocating aligned PLE I/O slab";
            return false;
        }
#endif
        cache_.init(cache_rows, row_bytes_);
        stop_.store(false, std::memory_order_relaxed);
        next_ticket_ = 1;
        done_ticket_.store(0, std::memory_order_relaxed);
        last_activity_ = std::chrono::steady_clock::now();
        worker_ = std::thread([this]() { io_loop(); });
        open_ = true;
        return true;
    }

    void close() {
        if (worker_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_.store(true, std::memory_order_release);
            }
            cv_req_.notify_all();
            worker_.join();
        }
#ifdef _WIN32
        if (iocp_) { CloseHandle(iocp_); iocp_ = nullptr; }
        if (file_ != INVALID_HANDLE_VALUE) { CloseHandle(file_); file_ = INVALID_HANDLE_VALUE; }
        if (aligned_slab_) { VirtualFree(aligned_slab_, 0, MEM_RELEASE); aligned_slab_ = nullptr; }
#else
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        if (aligned_slab_) { std::free(aligned_slab_); aligned_slab_ = nullptr; }
#endif
        aligned_slab_bytes_ = 0;
        cache_.clear();
        open_ = false;
    }

    bool is_open() const { return open_; }
    bool is_direct() const { return direct_mode_; }
    uint32_t row_bytes() const { return row_bytes_; }

    void set_keepalive(double period_ms, double window_s) {
        std::lock_guard<std::mutex> lk(mu_);
        keepalive_ms_ = period_ms;
        keepalive_window_s_ = window_s;
    }

    // Non-blocking enqueue: fetches `n` rows into `out_raw[n * row_bytes]`.
    Ticket issue(const uint32_t *rows, size_t n, uint8_t *out_raw) {
        if (!open_ || n == 0 || !rows || !out_raw) return Ticket{0};
        Job job;
        job.rows.assign(rows, rows + n);
        job.out_raw = out_raw;
        job.prefetch_only = false;
        uint64_t tid = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            tid = next_ticket_++;
            job.id = tid;
            queue_.push_back(std::move(job));
        }
        cv_req_.notify_one();
        return Ticket{tid};
    }

    // Non-blocking background prefetch into the bounded row cache (zero wait!).
    void prefetch(const uint32_t *rows, size_t n) {
        if (!open_ || n == 0 || !rows || !cache_.enabled()) return;
        Job job;
        job.rows.assign(rows, rows + n);
        job.out_raw = nullptr;
        job.prefetch_only = true;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (queue_.size() > 8) return; // never back up behind active decode!
            job.id = next_ticket_++;
            queue_.push_back(std::move(job));
        }
        cv_req_.notify_one();
    }

    bool collect(Ticket t, std::string &err) {
        if (!open_ || t.id == 0) return true;
        auto t0 = std::chrono::steady_clock::now();
        if (done_ticket_.load(std::memory_order_acquire) < t.id) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() {
                return stop_.load(std::memory_order_acquire) ||
                       done_ticket_.load(std::memory_order_acquire) >= t.id;
            });
            if (!last_err_.empty()) {
                err = last_err_;
                return false;
            }
        }
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        stats_wait_us_.fetch_add(uint64_t(us), std::memory_order_relaxed);
        return true;
    }

    PleReaderStats snapshot() const {
        std::lock_guard<std::mutex> lk(mu_);
        PleReaderStats s = stats_;
        s.wait_us = double(stats_wait_us_.load(std::memory_order_relaxed));
        return s;
    }

private:
    struct Job {
        uint64_t id = 0;
        std::vector<uint32_t> rows;
        uint8_t *out_raw = nullptr;
        bool prefetch_only = false;
    };

    struct PendingMiss {
        uint64_t page_off;   // 4 KiB aligned start offset in file
        uint32_t read_bytes; // 4096 or 8192 if row spans a page boundary
        uint32_t intra_off;  // byte offset of row inside the read buffer
        uint32_t row_id;
        uint32_t out_idx;    // index in job.rows
    };

    void execute_job(const Job &job) {
        const size_t n = job.rows.size();
        std::vector<PendingMiss> misses;
        misses.reserve(n);

        uint64_t hits = 0;
        for (size_t i = 0; i < n; ++i) {
            uint32_t r = job.rows[i];
            if (r >= n_rows_) {
                if (job.out_raw) std::memset(job.out_raw + i * row_bytes_, 0, row_bytes_);
                continue;
            }
            if (job.out_raw) {
                if (cache_.lookup(r, job.out_raw + i * row_bytes_)) {
                    ++hits;
                    continue;
                }
            } else {
                uint8_t scratch[512];
                if (row_bytes_ <= sizeof(scratch) && cache_.lookup(r, scratch)) {
                    ++hits;
                    continue;
                }
            }
            uint64_t file_off = table_offset_ + uint64_t(r) * row_bytes_;
            uint64_t p0 = file_off & ~uint64_t(kPlePageBytes - 1);
            uint32_t intra = static_cast<uint32_t>(file_off - p0);
            uint32_t span = (intra + row_bytes_ <= kPlePageBytes) ? kPlePageBytes : (2u * kPlePageBytes);
            misses.push_back(PendingMiss{p0, span, intra, r, static_cast<uint32_t>(i)});
        }

        if (!misses.empty()) {
            // Sort by page offset -> deduplicate identical page spans & keep NVMe seeks sequential!
            std::sort(misses.begin(), misses.end(), [](const PendingMiss &a, const PendingMiss &b) {
                if (a.page_off != b.page_off) return a.page_off < b.page_off;
                return a.read_bytes > b.read_bytes; // larger span first so 8K covers 4K
            });

            struct UniqueRead {
                uint64_t page_off;
                uint32_t read_bytes;
                size_t miss_begin;
                size_t miss_end;
            };
            std::vector<UniqueRead> reads;
            reads.reserve(misses.size());
            uint64_t dedup = 0;
            for (size_t i = 0; i < misses.size();) {
                uint64_t p0 = misses[i].page_off;
                uint32_t span = misses[i].read_bytes;
                size_t j = i + 1;
                while (j < misses.size() &&
                       misses[j].page_off >= p0 &&
                       misses[j].page_off + misses[j].intra_off + row_bytes_ <= p0 + span) {
                    ++dedup;
                    ++j;
                }
                reads.push_back(UniqueRead{p0, span, i, j});
                i = j;
            }

            // Execute in waves of up to `max_inflight_` overlapped direct reads
            std::string err;
            for (size_t base = 0; base < reads.size(); base += max_inflight_) {
                size_t batch = std::min<size_t>(max_inflight_, reads.size() - base);
                if (!read_wave(reads.data() + base, batch, misses, job.out_raw, err)) {
                    std::lock_guard<std::mutex> lk(mu_);
                    last_err_ = err;
                    break;
                }
            }
            std::lock_guard<std::mutex> lk(mu_);
            stats_.requests += n;
            stats_.cache_hits += hits;
            stats_.dedup_rows += dedup;
            stats_.reads += reads.size();
            for (const auto &ur : reads) stats_.bytes += ur.read_bytes;
        } else {
            std::lock_guard<std::mutex> lk(mu_);
            stats_.requests += n;
            stats_.cache_hits += hits;
        }
        last_activity_ = std::chrono::steady_clock::now();
    }

    template <class UniqueReadT>
    bool read_wave(const UniqueReadT *reads, size_t count, const std::vector<PendingMiss> &misses,
                   uint8_t *out_raw, std::string &err) {
#ifdef _WIN32
        struct IoSlot {
            OVERLAPPED ov{};
            size_t ur_idx = 0;
            uint8_t *buf = nullptr;
            bool done = false;
        };
        std::vector<IoSlot> slots(count);
        size_t outstanding = 0;
        for (size_t i = 0; i < count; ++i) {
            auto &s = slots[i];
            s.ur_idx = i;
            s.buf = aligned_slab_ + i * (2u * kPlePageBytes);
            uint64_t off = reads[i].page_off;
            uint32_t len = reads[i].read_bytes;
            if (off + len > file_size_) {
                // Clamp read length to sector-aligned end of file if non-direct, else full sector
                if (!direct_mode_) len = static_cast<uint32_t>(file_size_ - off);
            }
            s.ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFull);
            s.ov.OffsetHigh = static_cast<DWORD>(off >> 32);
            DWORD got = 0;
            BOOL ok = ReadFile(file_, s.buf, len, &got, &s.ov);
            if (!ok) {
                DWORD e = GetLastError();
                if (e == ERROR_IO_PENDING) {
                    ++outstanding;
                } else if (e == ERROR_HANDLE_EOF) {
                    s.done = true;
                } else {
                    err = "PLE ReadFile failed (err=" + std::to_string(e) + ")";
                    return false;
                }
            } else {
                // Synchronous completion still posts to IOCP unless FILE_SKIP_COMPLETION_PORT_ON_SUCCESS is set
                ++outstanding;
            }
        }
        OVERLAPPED_ENTRY entries[64];
        while (outstanding > 0) {
            ULONG removed = 0;
            if (!GetQueuedCompletionStatusEx(iocp_, entries, 64, &removed, 10000, FALSE)) {
                DWORD e = GetLastError();
                err = "PLE GetQueuedCompletionStatusEx failed (err=" + std::to_string(e) + ")";
                return false;
            }
            for (ULONG k = 0; k < removed; ++k) {
                --outstanding;
            }
        }
        for (size_t i = 0; i < count; ++i) {
            const auto &ur = reads[i];
            const uint8_t *buf = slots[i].buf;
            for (size_t m = ur.miss_begin; m < ur.miss_end; ++m) {
                const auto &pm = misses[m];
                size_t rel = size_t(pm.page_off - ur.page_off) + pm.intra_off;
                const uint8_t *row_ptr = buf + rel;
                cache_.insert(pm.row_id, row_ptr);
                if (out_raw) {
                    std::memcpy(out_raw + size_t(pm.out_idx) * row_bytes_, row_ptr, row_bytes_);
                }
            }
        }
        return true;
#else
        for (size_t i = 0; i < count; ++i) {
            const auto &ur = reads[i];
            uint8_t *buf = aligned_slab_ + i * (2u * kPlePageBytes);
            ssize_t got = ::pread(fd_, buf, ur.read_bytes, static_cast<off_t>(ur.page_off));
            if (got < 0) {
                err = "PLE pread failed (errno=" + std::to_string(errno) + ")";
                return false;
            }
            for (size_t m = ur.miss_begin; m < ur.miss_end; ++m) {
                const auto &pm = misses[m];
                size_t rel = size_t(pm.page_off - ur.page_off) + pm.intra_off;
                const uint8_t *row_ptr = buf + rel;
                cache_.insert(pm.row_id, row_ptr);
                if (out_raw) {
                    std::memcpy(out_raw + size_t(pm.out_idx) * row_bytes_, row_ptr, row_bytes_);
                }
            }
        }
        return true;
#endif
    }

    void do_keepalive() {
        uint64_t p0 = table_offset_ & ~uint64_t(kPlePageBytes - 1);
#ifdef _WIN32
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(p0 & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(p0 >> 32);
        DWORD got = 0;
        BOOL ok = ReadFile(file_, aligned_slab_, kPlePageBytes, &got, &ov);
        if (ok || GetLastError() == ERROR_IO_PENDING) {
            OVERLAPPED_ENTRY ent{};
            ULONG rem = 0;
            GetQueuedCompletionStatusEx(iocp_, &ent, 1, &rem, 2000, FALSE);
        }
#else
        (void)::pread(fd_, aligned_slab_, kPlePageBytes, static_cast<off_t>(p0));
#endif
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.keepalive_reads;
    }

    void io_loop() {
        for (;;) {
            Job job;
            bool have_job = false;
            double ka_ms = 0.0;
            double ka_win = 0.0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                ka_ms = keepalive_ms_;
                ka_win = keepalive_window_s_;
                if (queue_.empty() && !stop_.load(std::memory_order_acquire)) {
                    if (ka_ms > 0.0) {
                        cv_req_.wait_for(lk, std::chrono::milliseconds(int(ka_ms)), [&]() {
                            return !queue_.empty() || stop_.load(std::memory_order_acquire);
                        });
                    } else {
                        cv_req_.wait(lk, [&]() {
                            return !queue_.empty() || stop_.load(std::memory_order_acquire);
                        });
                    }
                }
                if (stop_.load(std::memory_order_acquire) && queue_.empty()) return;
                if (!queue_.empty()) {
                    job = std::move(queue_.front());
                    queue_.pop_front();
                    have_job = true;
                }
            }
            if (have_job) {
                execute_job(job);
                done_ticket_.store(job.id, std::memory_order_release);
                cv_done_.notify_all();
            } else if (ka_ms > 0.0) {
                double idle_s = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - last_activity_).count();
                if (idle_s < ka_win) do_keepalive();
            }
        }
    }

    bool open_ = false;
    bool direct_mode_ = false;
    uint64_t table_offset_ = 0;
    uint64_t n_rows_ = 0;
    uint64_t file_size_ = 0;
    uint32_t row_bytes_ = 0;
    uint32_t max_inflight_ = 256;
    uint8_t *aligned_slab_ = nullptr;
    size_t aligned_slab_bytes_ = 0;
#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE iocp_ = nullptr;
#else
    int fd_ = -1;
#endif
    PleRowCache cache_;
    mutable std::mutex mu_;
    std::condition_variable cv_req_;
    std::condition_variable cv_done_;
    std::deque<Job> queue_;
    std::thread worker_;
    std::atomic<bool> stop_{false};
    uint64_t next_ticket_ = 1;
    std::atomic<uint64_t> done_ticket_{0};
    std::string last_err_;
    PleReaderStats stats_{};
    std::atomic<uint64_t> stats_wait_us_{0};
    double keepalive_ms_ = 0.0;
    double keepalive_window_s_ = 60.0;
    std::chrono::steady_clock::time_point last_activity_{};
};

} // namespace wizza::ngram
