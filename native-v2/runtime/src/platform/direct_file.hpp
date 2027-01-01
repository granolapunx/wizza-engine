// Wizza Native Runtime — Multi-Thread Direct Async File Reader (Windows IOCP / Linux pread)
// Clean-room Wizza implementation. Zero Strata, zero llama.cpp.
// Strictly KERNEL32.DLL-only on Windows (CreateFileA + CreateIoCompletionPort + ReadFile).
// Provides high queue-depth NVMe reads without polluting the OS page cache.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace wizza::platform {

struct DirectCompletion {
    uint64_t tag = 0;
    uint32_t bytes = 0;
    bool ok = false;
};

class DirectFileReader {
public:
    DirectFileReader();
    ~DirectFileReader();
    DirectFileReader(const DirectFileReader &) = delete;
    DirectFileReader &operator=(const DirectFileReader &) = delete;

    // Opens `path` with unbuffered direct I/O when possible (falls back cleanly to buffered).
    // `io_threads == 0` picks hardware default (4 on Windows overlapped IOCP, 16 on Linux pread).
    bool open(const std::string &path, std::string &err, bool use_direct = true, int io_threads = 0);
    void close();

    bool is_open() const;
    bool is_direct() const;
    uint64_t file_size() const;
    uint32_t alignment() const;

    // Queue an async read (`offset` and `length` must be multiples of `alignment()` when `is_direct()`).
    void submit(uint64_t offset, void *aligned_dst, uint32_t length, uint64_t tag);

    // Wait for up to `max_out` completions (blocking up to `timeout_ms` for the first completion).
    size_t wait(DirectCompletion *out, size_t max_out, uint32_t timeout_ms = 5000);

    static void *alloc_aligned(size_t bytes, size_t align = 4096);
    static void free_aligned(void *ptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace wizza::platform
