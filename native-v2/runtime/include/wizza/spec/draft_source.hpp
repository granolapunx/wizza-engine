#pragma once
#include "wizza/spec/suffix_drafter.hpp"
#include <memory>

namespace wizza::spec {
// Source IDs are assigned in registration order. The prompt is source 0.
// A source may inspect pending rows but only append() commits tokens.
struct DraftSource {
    virtual ~DraftSource() = default;
    virtual const char* name() const = 0;
    virtual void reset() {}
    virtual void append(const int32_t*,size_t) {}
    virtual int propose(const int32_t*,int,int,int,int32_t*,int*) = 0;
};
class PromptLookupSource final : public DraftSource {
    SuffixDrafter& history_;
public:
    explicit PromptLookupSource(SuffixDrafter& history) : history_(history) {}
    const char* name() const override { return "prompt-lookup"; }
    void reset() override { history_.reset(); }
    void append(const int32_t* p,size_t n) override { history_.append(p,n); }
    int propose(const int32_t* tail,int length,int staged,int cap,int32_t* out,int* score) override;
};
using DraftRegistry = std::vector<std::unique_ptr<DraftSource>>;
DraftRegistry& extra_draft_sources();
int propose_from_sources(DraftSource& primary,const int32_t* tail,int length,int staged,
                         int cap,int minimum,int32_t* output,int* score,int* origin);
}
