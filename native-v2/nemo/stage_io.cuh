// File miss queue. The CUDA transfer stream owns each request until all
// ranges have been copied. Workers only touch immutable GGUF spans and
// disjoint slices of pinned host scratch. No CUDA calls from graph callbacks.
struct ScatterIO;
struct ExpertStage {
    const byte_t *up, *down;
    size_t a,c;
    int *ids,*miss,n;
    byte_t *scratch;
    ScatterIO *pool;
};
struct ScatterIO {
#ifdef _WIN32
    using Hint = BOOL (WINAPI *)(HANDLE,ULONG_PTR,PWIN32_MEMORY_RANGE_ENTRY,ULONG);
    Hint hint=nullptr;
#endif
    struct Span { const byte_t *from; byte_t *to; size_t bytes; };
    // At most 8 target rows, ten experts per row, two projections per expert.
    Span jobs[8*K*2];
    int count=0, active=0;
    std::atomic<int> cursor{0};
    std::mutex lock;
    std::condition_variable wake,drained;
    std::vector<std::thread> workers;
    uint64_t generation=0;
    bool end=false;
    void copy() {
        for(;;) {
            int j=cursor.fetch_add(1,std::memory_order_relaxed);
            if(j>=count) return;
            auto &job=jobs[j];
            memcpy(job.to,job.from,job.bytes);
        }
    }
    void start(int n) {
#ifdef _WIN32
        if(!getenv("WIZZA_NEMO_NO_HINT"))
            hint=reinterpret_cast<Hint>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"),"PrefetchVirtualMemory"));
#endif
        for(int i=1;i<n;i++) {
            try {
                workers.emplace_back([this](){
                    uint64_t last=0;
                    std::unique_lock<std::mutex> guard(lock);
                    while(true) {
                        wake.wait(guard,[&](){return end || generation!=last;});
                        if(end) return;
                        last=generation;
                        guard.unlock();
                        copy();
                        guard.lock();
                        if(!--active) drained.notify_one();
                    }
                });
            } catch (const std::system_error &) {break;}
        }
    }
    ~ScatterIO() {
        {std::lock_guard<std::mutex> guard(lock);end=true;}
        wake.notify_all();
        for(auto &t:workers)t.join();
    }
    void run(const ExpertStage &s) {
        count=0;
        for(int i=0;i<s.n;i++) if(s.miss[i]) {
            size_t id=s.ids[i];
            jobs[count++]={s.up+id*s.a,s.scratch+i*s.a,s.a};
            jobs[count++]={s.down+id*s.c,s.scratch+s.n*s.a+i*s.c,s.c};
        }
        if(!count) return;
#ifdef _WIN32
        // Submit only the exact misses, including both projections. Windows
        // can coalesce disk reads without serial faults for each 4 KiB page.
        if(hint) {
            WIN32_MEMORY_RANGE_ENTRY ranges[8*K*2];
            for(int i=0;i<count;i++)
                ranges[i]={const_cast<byte_t*>(jobs[i].from),jobs[i].bytes};
            hint(GetCurrentProcess(),count,ranges,0);
        }
#endif
        cursor.store(0,std::memory_order_relaxed);
        if(workers.empty()) {copy();return;}
        std::unique_lock<std::mutex> guard(lock);
        active=int(workers.size());
        generation++;
        guard.unlock();
        wake.notify_all();
        copy();
        guard.lock();
        drained.wait(guard,[&](){return !active;});
    }
};
static void CUDART_CB gather_experts(void *opaque) {
    const auto &s=*static_cast<const ExpertStage*>(opaque);
    s.pool->run(s);
}

