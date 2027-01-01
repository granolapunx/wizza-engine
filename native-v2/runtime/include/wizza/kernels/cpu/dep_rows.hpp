#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

namespace wizza::kernels::cpu {
template<int MaxJobs>
class DepRows {
    static_assert(MaxJobs>0 && MaxJobs<=4096);
    // Boundaries include the zero sentinel. Access after make() is read-only
    // so all pool workers share one allocation-free index for both products.
    std::array<int,MaxJobs+1> edges_;
    int used_=0;

    static int split(int row_count,int piece,int count) noexcept {
        const int64_t blocks=row_count/16;
        return 16*int((blocks*piece+count/2)/count);
    }
public:
    struct Range { int expert, first, last; };

    template<class Job>
    bool make(const Job* work,int jobs,int parts,int ff,int hidden) noexcept {
        used_=0;
        const int narrow=std::min(ff,hidden);
        if (!work || jobs<1 || jobs>MaxJobs || parts<1 || parts>4096 ||
            narrow<=0 || ((ff|hidden)&15) || parts>narrow/16) return false;
        edges_[0]=0;
        for (int e=0;e<jobs;++e) {
            const int count=work[e].nt;
            if (count<1 || count>16) return false;
            edges_[e+1]=edges_[e]+count+2;
        }
        const int64_t pool=int64_t(jobs)*(parts-1);
        const int scale=edges_[jobs];
        for (int edge=1;edge<=jobs;++edge) {
            const int target=edge+int((edges_[edge]*pool+scale/2)/scale);
            if (target-edges_[edge-1]>narrow/16) return false;
            edges_[edge]=target;
        }
        used_=jobs;
        return true;
    }
    int tasks(int e) const noexcept { return edges_[e+1]-edges_[e]; }
    Range range(int task,int rows) const noexcept {
        if (task<0 || !used_ || task>=edges_[used_]) return {-1,0,0};
        // Most layers have only one or two misses. Large cold windows
        // use binary search rather than scanning all previous jobs.
        int e=0;
        if (task>=edges_[1]) {
            const auto* base=edges_.data();
            e=int(std::upper_bound(base+2,base+used_+1,task)-base)-1;
        }
        const int p=task-edges_[e], count=tasks(e);
        return {e,split(rows,p,count),split(rows,p+1,count)};
    }
};
}
