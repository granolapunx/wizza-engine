#pragma once
#include <vector>
#include <algorithm>
#include <cstdio>
namespace wizza::qwen4 {
// The process mask and physical core list come from the runtime. Partition
// that list by the last-level cache exposed by the OS, never by CPU name.
inline std::vector<std::vector<unsigned>> cache_domains(const std::vector<unsigned>& cores) {
    std::vector<std::vector<unsigned>> out;
#ifdef _WIN32
    DWORD bytes=0;
    GetLogicalProcessorInformationEx(RelationCache,nullptr,&bytes);
    std::vector<unsigned char> buf(bytes);
    if(!bytes || !GetLogicalProcessorInformationEx(RelationCache,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),&bytes)) return {};
    for(DWORD i=0;i<bytes;) {
        auto *r=reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()+i);
        if(!r->Size || r->Size>bytes-i) return {};
        i+=r->Size;
        if(r->Cache.Level!=3 || r->Cache.GroupMask.Group!=0) continue;
        std::vector<unsigned> group;
        for(unsigned cpu:cores)
            if(cpu<sizeof(DWORD_PTR)*8 && (r->Cache.GroupMask.Mask & (DWORD_PTR(1)<<cpu))) group.push_back(cpu);
        if(!group.empty()) out.push_back(group);
    }
#elif defined(__linux__)
    std::vector<int> keys;
    for(unsigned cpu:cores) {
        char path[192];
        std::snprintf(path,sizeof(path),"/sys/devices/system/cpu/cpu%u/cache/index3/id",cpu);
        auto *f=std::fopen(path,"r");
        if(!f) return {};
        int id=-1;
        bool ok=std::fscanf(f,"%d",&id)==1;
        std::fclose(f);
        if(!ok) return {};
        auto pos=std::find(keys.begin(),keys.end(),id)-keys.begin();
        if(size_t(pos)==keys.size()) { keys.push_back(id); out.emplace_back(); }
        out[pos].push_back(cpu);
    }
#endif
    std::vector<unsigned> check,expected=cores;
    for(auto &domain:out) check.insert(check.end(),domain.begin(),domain.end());
    std::sort(check.begin(),check.end());
    std::sort(expected.begin(),expected.end());
    if(check!=expected) return {};
    return out;
}
inline std::vector<unsigned> interleave(const std::vector<std::vector<unsigned>> &groups) {
    std::vector<unsigned> list;
    for(size_t j=0;;++j) {
        auto before=list.size();
        for(const auto &g:groups) if(j<g.size()) list.push_back(g[j]);
        if(before==list.size()) return list;
    }
}
}
