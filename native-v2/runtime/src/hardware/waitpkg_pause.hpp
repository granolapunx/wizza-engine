// Wizza Native Runtime — x86 WAITPKG (UMONITOR/UMWAIT) Escalating Pause Helper
// Clean-room Wizza implementation. Zero Strata, zero llama.cpp.
// Saves CPU package power on idle/waiting MoE workers (shifting thermal/power budget
// to the GPU on laptops and dense nodes) while preserving sub-microsecond wakeup on
// generation-line writes. Falls back cleanly to _mm_pause() / ARM64 yield when absent.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <thread>

#if defined(_MSC_VER) && defined(_M_X64) && !defined(__clang__)
#include <immintrin.h>
#include <intrin.h>
#define WIZZA_HAS_MSVC_WAITPKG 1
#else
#define WIZZA_HAS_MSVC_WAITPKG 0
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#endif

namespace wizza::hw {

inline bool cpu_has_waitpkg() {
    static const bool supported = []() -> bool {
#if WIZZA_HAS_MSVC_WAITPKG
        int info[4] = {};
        __cpuidex(info, 7, 0);
        return ((info[2] >> 5) & 1) != 0; // CPUID.(EAX=7,ECX=0):ECX.WAITPKG[bit 5]
#else
        return false;
#endif
    }();
    return supported;
}

inline void cpu_relax_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

// Escalating wait on `addr`:
//   - If WAITPKG is supported (and not disabled via WIZZA_CPU_UMWAIT=0), enters C0.1
//     for short waits and escalates to C0.2 once `spin_count >= esc_spins`.
//   - Otherwise falls back directly to `_mm_pause()` / ARM64 `yield`.
inline void wait_on_line(const void *addr, uint64_t spin_count,
                         uint64_t window_cycles = 250000ull,
                         uint64_t esc_spins = 128ull) {
#if WIZZA_HAS_MSVC_WAITPKG
    static const bool enabled = []() -> bool {
        if (!cpu_has_waitpkg()) return false;
        const char *e = std::getenv("WIZZA_CPU_UMWAIT");
        return !(e && e[0] == '0');
    }();
    if (enabled && addr) {
        const unsigned ctrl = (spin_count >= esc_spins) ? 0u : 1u; // 1=C0.1 light, 0=C0.2 deep
        _umonitor(const_cast<void *>(addr));
        _umwait(ctrl, __rdtsc() + window_cycles);
        return;
    }
#else
    (void)addr;
    (void)spin_count;
    (void)window_cycles;
    (void)esc_spins;
#endif
    cpu_relax_pause();
}

} // namespace wizza::hw
