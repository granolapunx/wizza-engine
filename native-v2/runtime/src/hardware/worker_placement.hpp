#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>
#include <cstdio>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace wizza::runtime {
// Placement is only applied by owned worker threads. Leave the first core
// for the dispatch thread and never modify the application affinity mask.
struct WorkerPlacement {
    std::vector<unsigned> cores;
    WorkerPlacement() {
#ifdef _WIN32
        DWORD_PTR allowed=0,system=0;
        if(GetActiveProcessorGroupCount()!=1 ||
           !GetProcessAffinityMask(GetCurrentProcess(),&allowed,&system)) return;
        DWORD bytes=0;
        GetLogicalProcessorInformationEx(RelationProcessorCore,nullptr,&bytes);
        if(!bytes) return;
        std::vector<unsigned char> buf(bytes);
        if(!GetLogicalProcessorInformationEx(RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),&bytes)) return;
        std::vector<std::pair<int,unsigned>> order;
        for(DWORD off=0;off<bytes;) {
            auto *p=reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()+off);
            if(!p->Size || p->Size>bytes-off) return;
            if(p->Relationship==RelationProcessorCore && p->Processor.GroupCount==1) {
                const auto mask=p->Processor.GroupMask[0].Mask & allowed;
                for(unsigned i=0;i<sizeof(mask)*8;++i) if(mask & (DWORD_PTR(1)<<i)) {
                    order.emplace_back(-int(p->Processor.EfficiencyClass),i);
                    break;
                }
            }
            off+=p->Size;
        }
        std::sort(order.begin(),order.end());
        for(auto item:order) cores.push_back(item.second);
#elif defined(__linux__)
        cpu_set_t allowed;
        if(sched_getaffinity(0,sizeof(allowed),&allowed)!=0) return;
        std::vector<unsigned> seen;
        for(int i=0;i<CPU_SETSIZE;++i) if(CPU_ISSET(i,&allowed)) {
            char name[160];
            std::snprintf(name,sizeof(name),"/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list",i);
            FILE *f=std::fopen(name,"r");
            if(!f) { cores.clear(); return; }
            unsigned first=0;
            bool ok=std::fscanf(f,"%u",&first)==1;
            std::fclose(f);
            if(!ok) { cores.clear(); return; }
            if(std::find(seen.begin(),seen.end(),first)!=seen.end()) continue;
            seen.push_back(first);
            cores.push_back(i);
        }
#endif
    }
    // Bind worker `index` (1..N-1) to physical core `cores[index - 1]`, keeping the
    // LAST physical core (`cores.back()`) strictly free for the host/CUDA dispatch thread!
    // On dual-CCD Ryzen (e.g. 12C/24T 7900), workers 1..6 all sit inside CCD0 (0,2,4,6,8,10)
    // sharing one 32 MiB L3 cache while host sits on CCD1 (logical 22) with zero contention.
    void bind_worker(unsigned index) const {
        if(!index || cores.size() < 2) return;
        const size_t usable = cores.size() - 1;
        const unsigned slot = index - 1;
        if(slot >= usable) return;
#ifdef _WIN32
        SetThreadAffinityMask(GetCurrentThread(),DWORD_PTR(1)<<cores[slot]);
#elif defined(__linux__)
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(cores[slot],&mask);
        sched_setaffinity(0,sizeof(mask),&mask);
#endif
    }
    void bind_host() const {
        if(cores.size() < 2) return;
#ifdef _WIN32
        SetThreadAffinityMask(GetCurrentThread(),DWORD_PTR(1)<<cores.back());
#elif defined(__linux__)
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(cores.back(),&mask);
        sched_setaffinity(0,sizeof(mask),&mask);
#endif
    }
    // Lower background I/O & prefetch thread priority so NVMe/DMA maintenance
    // never preempts active GPU dispatch or AVX-512 MoE compute workers.
    static void set_background_io_priority() {
#ifdef _WIN32
        if (!SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN)) {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
#elif defined(__linux__)
#ifdef SYS_ioprio_set
        // IOPRIO_WHO_PROCESS = 1, IOPRIO_CLASS_IDLE = 3 << 13
        (void)syscall(SYS_ioprio_set, 1, 0, (3 << 13));
#endif
        (void)nice(10);
#endif
    }
};
}
