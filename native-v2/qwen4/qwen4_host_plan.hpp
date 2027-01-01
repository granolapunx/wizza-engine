#pragma once
#include "qwen4_topology.hpp"
#include "../runtime/src/memory/pinned_arena.hpp"
#include <algorithm>
#include <chrono>
#include <vector>
#include <cstdint>
#include <cmath>
#include <thread>
#include <cstdlib>
#include <cstring>

namespace wizza::qwen4 {
// Prefer OS-reclaimable GGUF pages. No second weight copy, working-set
// privilege or page-file reservation. Leave room for the foreground app.
inline uint64_t page_budget() {
    uint64_t available=0, physical=0;
#if defined(_WIN32)
    MEMORYSTATUSEX mem{};
    mem.dwLength=sizeof(mem);
    if (GlobalMemoryStatusEx(&mem)) {
        available=std::min(mem.ullAvailPhys,mem.ullAvailPageFile);
        physical=mem.ullTotalPhys;
    }
#elif defined(__linux__)
    FILE *f=fopen("/proc/meminfo","r");
    if (f) {
        char line[192]; unsigned long long kb=0;
        while (fgets(line,sizeof(line),f)) {
            if (sscanf(line,"MemAvailable: %llu kB",&kb)==1) available=kb*1024;
            if (sscanf(line,"MemTotal: %llu kB",&kb)==1) physical=kb*1024;
        }
        fclose(f);
    }
#endif
    uint64_t reserve=std::max<uint64_t>(uint64_t(4)<<30,physical/10);
    return available>reserve ? available-reserve : 0;
}

// Read-only file-backed prefetch (`PrefetchVirtualMemory` / `MADV_WILLNEED`) does not
// consume private pagefile commit charge on Windows; bound by physical available RAM only.
inline uint64_t phys_budget() {
    uint64_t available=0, physical=0;
#if defined(_WIN32)
    MEMORYSTATUSEX mem{};
    mem.dwLength=sizeof(mem);
    if (GlobalMemoryStatusEx(&mem)) {
        available=mem.ullAvailPhys;
        physical=mem.ullTotalPhys;
    }
#elif defined(__linux__)
    return page_budget();
#endif
    uint64_t reserve=std::max<uint64_t>(uint64_t(6)<<30,physical/8);
    return available>reserve ? available-reserve : 0;
}

inline bool hint_ram(const uint8_t *src, size_t len) {
    if (!src || !len) return false;
#if defined(_WIN32)
    struct Entry { void* address; SIZE_T size; };
    using Hint = BOOL (WINAPI *)(HANDLE,ULONG_PTR,Entry*,ULONG);
    static auto hint=reinterpret_cast<Hint>(
        GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory"));
    if (!hint) return false;
    constexpr size_t chunk = size_t(256)<<20;
    for (size_t i=0;i<len;i+=chunk) {
        Entry e={const_cast<uint8_t*>(src+i), std::min(len-i,chunk)};
        if (!hint(GetCurrentProcess(),1,&e,0)) return false;
    }
    return true;
#elif defined(__linux__)
    const size_t page=sysconf(_SC_PAGESIZE);
    if (!page || page> (1u<<22)) return false;
    const auto off=reinterpret_cast<uintptr_t>(src)%page;
    return madvise(const_cast<uint8_t*>(src)-off,len+off,MADV_WILLNEED)==0;
#else
    return false;
#endif
}

// Backed by wizza::mem::PinnedArena: 2 MiB large pages (Windows MEM_LARGE_PAGES /
// Linux MAP_HUGE_2MB + cgroup v2 & buddyinfo checks), THP fallback, never modifies OS privileges.
struct ExpertRam {
    wizza::mem::PinnedArena arena;
    uint8_t *data=nullptr;
    size_t size=0;
    bool large=false;
    ExpertRam()=default;
    ExpertRam(const ExpertRam&)=delete;
    ExpertRam& operator=(const ExpertRam&)=delete;
    ~ExpertRam()=default;
    bool allocate(size_t n, bool allow_regular) {
        const bool ok=arena.allocate(n, allow_regular);
        data=arena.data;
        size=arena.size;
        large=arena.large;
        return ok;
    }
    void release() {
        arena.release();
        data=nullptr;
        size=0;
        large=false;
    }
};
// Compare index extraction for each IQ gate type using actual model rows.
// No weights are repacked. Calibrate before counters or KV state are live.
template<class Layers>
void choose_iq_unpack(CpuMoePool &pool,const Layers &layers,int n_experts) {
    const char *mode=std::getenv("WIZZA_CPU_IQ_PACK");
    if ((mode && std::strcmp(mode,"auto")) || !pool.use_vnni ||
        n_experts<4 || (pool.H&255)) return;
    unsigned selected=0;
    for(int ty:{22,16,23}) {
        if(ty!=23 && !cpu_iq_deposit()) continue;
        auto it=std::find_if(layers.begin(),layers.end(),[ty](const auto &d){
            return d.gate_ty==ty && d.up_ty==ty && d.host_gate_base &&
                   d.host_up_base && d.host_down_base;
        });
        if (it==layers.end()) continue;
        const unsigned bit=ty==22?1u:ty==16?2u:4u;
        const auto &d=*it;
        std::vector<float> x(4*pool.H), y(x.size()), ref(x.size());
        for(size_t i=0;i<x.size();++i) x[i]=float(int((i*17)%127)-63)/64.f;
        double ratios[10]{};
        int wins=0;
        bool exact=true;
        for(int trial=0;trial<10 && exact;++trial) {
            CpuMissTask tasks[6]{};
            for(int j=0;j<6;j++) {
                size_t expert=(trial*6+j)%n_experts;
                auto &t=tasks[j];
                t.wg=d.host_gate_base+expert*d.gate_exp_bytes;
                t.wu=d.host_up_base+expert*d.up_exp_bytes;
                t.wd=d.host_down_base+expert*d.down_exp_bytes;
                t.gate_ty=d.gate_ty; t.up_ty=d.up_ty; t.down_ty=d.down_ty;
                t.gate_row_b=d.gate_row_b; t.up_row_b=d.up_row_b; t.down_row_b=d.down_row_b;
                t.cnt=j<4?1:(j==4?2:4);
                for(int k=0;k<t.cnt;++k) { t.rows[k]=(j+k)%4; t.wts[k]=.125f; }
            }
            pool.iq_pack=0;
            pool.run_misses(x.data(),4,tasks,6,ref.data());
            double times[2]={};
            for(int j=0;j<2;++j) {
                const int k=(j+trial)&1;
                pool.iq_pack=k?bit:0;
                auto start=std::chrono::steady_clock::now();
                pool.run_misses(x.data(),4,tasks,6,y.data());
                times[k]=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
                exact &= std::memcmp(y.data(),ref.data(),y.size()*sizeof(float))==0;
            }
            ratios[trial]=times[0]>0 ? times[1]/times[0] : 1;
            wins+=ratios[trial]<1;
        }
        std::sort(ratios,ratios+10);
        if(exact && wins>=7 && .5*(ratios[4]+ratios[5])<.94) selected|=bit;
    }
    pool.iq_pack=selected;
}

// Compare real quant pairs on this CPU. Match one decode row and several
// grouped rows. Warm each candidate on the same weights before timing.
template<class Layers>
int choose_workers(const Layers& layers, int H, int ffn,
                   runtime::WorkerPlacement &placement, bool &pinned, int expert_count, int *tile_mode=nullptr) {
    const int hw=std::max(1,int(std::thread::hardware_concurrency()));
    const int phys=placement.cores.empty()?(hw>=16 ? hw/2 : hw):int(placement.cores.size());
    const int upper=std::min(20,phys);
    if (upper<=3) return upper;
    // Weight every quant combination by its actual layer frequency.
    for(const auto &d:layers)
        if(!d.host_gate_base || !d.host_up_base || !d.host_down_base) return 0;
    if(layers.empty()) return 0;
    std::vector<float> x(H*4), y(H*4);
    for (int i=0;i<4*H;++i) x[i]=float((17*i)%97-48)/64.f;
    // Match real M=8 speculative verify miss batch size (8 on Qwen4, 12 on Flash Next 512E)
    // so dual-CCD calibration measures realistic cold-DRAM miss concurrency (never under-threads!).
    const int n_bench = (H > 2048) ? 12 : 8;
    // Spread calibration across 16 disjoint banks (~160-300 MiB, larger than dual-CCD L3!)
    // so we measure REAL cold-DRAM bandwidth instead of L3-resident synthetic speedup.
    CpuMissTask bank[16][12]{}, direct[16][2]{};
    const int stride_e = std::max(1, expert_count / (16 * n_bench));
    for(int i=0;i<16;++i) for(int j=0;j<n_bench;++j) {
        const auto &d=layers[((i*n_bench+j)*17u)%layers.size()];
        auto &a=bank[i][j];
        const size_t e=size_t(((i*n_bench+j)*stride_e)%expert_count);
        a.wg=d.host_gate_base+e*d.gate_exp_bytes;
        a.wu=d.host_up_base+e*d.up_exp_bytes;
        a.wd=d.host_down_base+e*d.down_exp_bytes;
        a.gate_ty=d.gate_ty; a.up_ty=d.up_ty; a.down_ty=d.down_ty;
        a.gate_row_b=d.gate_row_b; a.up_row_b=d.up_row_b; a.down_row_b=d.down_row_b;
        a.cnt=j%8<5 ? 1 : (j%8==7 ? 4 : 2);
        for(int c=0;c<a.cnt;++c) { a.rows[c]=(j+c)%4; a.wts[c]=0.125f; }
        if(j<2) {
            direct[i][j]=a;
            direct[i][j].cnt=1;
            direct[i][j].rows[0]=0;
        }
    }
    double best=1e30;
    int chosen=0;
    const auto domains=cache_domains(placement.cores);
    const int half_ccd=domains.size()>1?std::clamp(int(domains.front().size()),2,upper):std::max(2,upper/2);
    std::vector<int> cands = {half_ccd, std::min(upper, half_ccd + 1), (upper*2+1)/3, std::max(2, upper - 1), upper};
    std::sort(cands.begin(), cands.end());
    cands.erase(std::unique(cands.begin(), cands.end()), cands.end());

    const bool bind=!placement.cores.empty();
    const auto original=placement.cores;
    const auto striped=interleave(domains);
    auto winner_order=original;
    for(int workers:cands) {
      if(bind && workers>int(original.size())) continue;
      for(int layout=0;layout<(domains.size()>1 ? 3 : 1);++layout) {
        if(layout==1 && workers>half_ccd) continue;
        if(layout==2 && (workers==upper || striped==original)) continue;
        placement.cores=layout==2?striped:original;
        if(layout==1) std::swap(placement.cores[workers-1],placement.cores.back());
        CpuMoePool pool;
        pool.init(H,ffn,workers,bind?&placement:nullptr);
        double cost[9];
        for(int i=-2;i<9;++i) {
            int bi = (i + 16) & 15;
            auto t=std::chrono::steady_clock::now();
            pool.run_misses(x.data(),1,direct[bi],2,y.data());
            pool.run_misses(x.data(),4,bank[bi],n_bench,y.data());
            if (i>=0) cost[i]=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
        }
        std::sort(cost,cost+9);
        double latency=.75*cost[4]+.25*cost[7];
        // Require a real >= 4% cold-DRAM win before crossing dual-CCD boundaries (avoids OS jitter flips).
        double hurdle = (chosen == 0) ? 1.0 : ((workers > half_ccd + 1 && chosen <= half_ccd + 1) ? .96 : .98);
        if(latency < best*hurdle) { best=latency; chosen=workers; pinned=bind; winner_order=placement.cores; }
      }
    }
    placement.cores=winner_order;
    if (tile_mode && chosen>1) {
        // Reuse the existing disjoint calibration banks. The initial static
        // dispatch is the reference for each bank. Never calibrate on output
        // text or change thread ownership during a generation.
        CpuMoePool trial;
        trial.init(H,ffn,chosen,pinned?&placement:nullptr);
        std::vector<float> baseline(y.size());
        constexpr int modes[]={0,1,3};
        double scores[3][8]={};
        bool exact[3]={true,true,true};
        for (int b=0;b<8;b++) {
            trial.tile_mode=0;
            trial.run_misses(x.data(),4,bank[b],n_bench,baseline.data());
            for (int a=0;a<3;a++) {
                int k=(a+b)%3;
                trial.tile_mode=modes[k];
                auto t=std::chrono::steady_clock::now();
                trial.run_misses(x.data(),4,bank[b],n_bench,y.data());
                scores[k][b]=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
                exact[k] &= std::memcmp(y.data(),baseline.data(),y.size()*sizeof(float))==0;
            }
        }
        *tile_mode=0;
        double winner=1e30;
        for(int k=0;k<3;++k) {
            std::sort(scores[k],scores[k]+8);
            const double cost=.4*(scores[k][3]+scores[k][4])+.2*scores[k][6];
            if (exact[k] && (k==0 || cost < .94*winner)) {
                winner=cost;
                *tile_mode=modes[k];
            }
        }
    }
    return chosen;
}
} // namespace wizza::qwen4
