#include "wizza/core/arch_defaults.hpp"
#include "wizza/core/rtx_chunk.hpp"
#include "wizza/core/pcie_share_rule.hpp"
#include "wizza/kernels/rtx_grid.hpp"
#include "wizza/platform/host_limits.hpp"
#include "wizza/prefill/own_only_switches.hpp"
#include "wizza/hypercore_abi.h"
#include "wizza/runtime_abi.h"
#include "wizza/execution.h"
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <limits>

using namespace wizza;
using namespace wizza::core;
using namespace wizza::kernels;
using namespace wizza::platform::host_limits;

static_assert(rtx_grid_limit(56, 3, true) == 156);
static_assert(rtx_grid_limit(56, 3, false) == 162);
static_assert(rtx_grid_limit(0, 3, false) == 1);
static_assert(rtx_grid_limit(2, 0, true) == 1);
static_assert(rtx_grid_limit(INT_MAX, INT_MAX, false) == INT_MAX);
static_assert(rtx_grid_size(64, 900) == 64);
static_assert(rtx_grid_size(64, 7) == 7);
static_assert(rtx_grid_size(64, 0) == 64);
static_assert(smaller_rtx_chunk(32768) == 16384 && smaller_rtx_chunk(16384) == 8192);
static_assert(smaller_rtx_chunk(8192) == 0);
static_assert(prefill_loan_ram_mib(13, false) == 6 && prefill_loan_ram_mib(13, true) == 13);
static_assert(commit_pressure(UINT64_MAX, UINT64_MAX, 1));
static_assert(!commit_pressure(10, 7, 3) && commit_pressure(10, 11, 0));
static_assert(arena_skip_thp_request("1", false, false));
static_assert(!arena_skip_thp_request("0", false, true));

int main() {
    for (const auto* invalid : {"-1", "1GB", "18446744073709551616", ""}) {
        assert(prefill_ram_reserve_mib(invalid, true) == 6144);
        assert(prefill_ram_reserve_mib(invalid, false) == 3072);
    }
    assert(prefill_ram_reserve_mib("0", true) == 0);
    assert(prefill_ram_reserve_mib("8192", false) == 8192);
    assert(pcie_auto_split_default(true, false, nullptr));
    assert(!pcie_auto_split_default(true, false, "0"));
    assert(pcie_share_for(1., 30., .95, true) == .10);
    assert(pcie_share_for(100., 1., .60, true) == .60);
    std::vector<std::string> names;
    int installed = 0;
    prefill::own_only_apply_defaults(
        [](const char* k) { return std::strcmp(k, "WIZZA_PF_FUSED") ? nullptr : "0"; },
        [&](const char*) { ++installed; }, names);
    assert(names.size() == 8 && installed == 8);
    assert(prefill::own_only_user_named("WIZZA_PF_FUSED", "0", names));
    assert(!prefill::own_only_user_named("WIZZA_PF_FUSED_TQ", "1", names));
#ifdef _WIN32
    _putenv_s("WIZZA_GDN_TC", "0");
    _putenv_s("WIZZA_CKPT_POOL", "");
#else
    setenv("WIZZA_GDN_TC", "0", 1);
    unsetenv("WIZZA_CKPT_POOL");
#endif
    configure_rtx_workers(1);
    assert(!std::getenv("WIZZA_CKPT_POOL"));
    configure_rtx_workers(4);
    assert(std::strcmp(std::getenv("WIZZA_GDN_TC"), "0") == 0);
    assert(std::strcmp(std::getenv("WIZZA_CKPT_POOL"), "1") == 0);
}
