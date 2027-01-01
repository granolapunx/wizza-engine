// cl /std:c++17 /EHsc /O2 /I native-v2/engine/include tools/check_dep_rows.cpp
#include "wizza/kernels/cpu/dep_rows.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
struct Job { int nt; };
using Plan = wizza::kernels::cpu::DepRows<96>;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "Failed at line %d\n", __LINE__); std::exit(1); } } while (0)

static void verify(const Plan& plan, int total, int count, int rows) {
    int next[96] = {}, seen[96] = {};
    for (int i = 0; i < total; ++i) {
        auto part = plan.range(i, rows);
        CHECK(part.expert >= 0 && part.expert < count);
        CHECK(part.first == next[part.expert]);
        CHECK(part.last > part.first && part.last <= rows && part.last % 16 == 0);
        ++seen[part.expert];
        next[part.expert] = part.last;
    }
    for (int i = 0; i < count; ++i) {
        CHECK(next[i] == rows);
        CHECK(seen[i] == plan.tasks(i));
    }
}

int main() {
    Plan p;
    Job jobs[96]{};
    CHECK(!p.make(jobs, 0, 4, 512, 2048));
    CHECK(!p.make(jobs, 97, 4, 512, 2048));
    CHECK(!p.make(jobs, 1, 4, 512, 2048));
    jobs[0].nt = 8; jobs[1].nt = 1;
    CHECK(!p.make(jobs, 1, 4, 511, 2048));
    CHECK(!p.make(jobs, 1, 33, 512, 2048));
    CHECK(p.make(jobs, 2, 9, 512, 2048));
    CHECK(p.tasks(0) > p.tasks(1));
    verify(p, 18, 2, 512);
    verify(p, 18, 2, 2048);
    int passed = 0, skipped = 0;
    std::mt19937 gen(1337);
    for (int i = 0; i < 20000; ++i) {
        const int count = 1 + gen() % 96;
        const int requested = 1 + gen() % 128;
        const int pieces = (requested + count - 1) / count;
        const int ff = (1 + gen() % 64) * 16, hidden = (1 + gen() % 256) * 16;
        for (int e = 0; e < count; ++e) jobs[e].nt = 1 + gen() % 8;
        if (!p.make(jobs, count, pieces, ff, hidden)) { ++skipped; continue; }
        CHECK(p.end[count-1] == pieces * count);
        verify(p, pieces * count, count, ff);
        verify(p, pieces * count, count, hidden);
        ++passed;
    }
    CHECK(passed > 16000 && skipped > 0);
    std::printf("PASS aligned weighted CPU row splits: %d covered, %d guarded fallbacks\n", passed, skipped);
}
