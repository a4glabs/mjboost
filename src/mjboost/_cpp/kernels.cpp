// Compiled kernels of MJBoost (the C++ counterpart of _numba.py; same results bit for bit).
//
// A plain shared library behind a C interface, loaded with ctypes by _kernels.py; the Python module below exists
// only so that the usual build tools make and install it. LAPACK (dpotrf, dgelsd) comes from scipy: _kernels.py
// passes the two function pointers of scipy.linalg.cython_lapack to mjb_init.
#include <Python.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#ifndef _WIN32
#include <unistd.h>
#define MJB_EXPORT extern "C" __attribute__((visibility("default")))
static long process_id() { return (long)getpid(); }
#else
#define MJB_EXPORT extern "C" __declspec(dllexport)
static long process_id() { return 0; }                  // no fork
#endif

enum { MAX_INITS = 64, MAX_KNOTS = 512, MAX_SLOTS = 4096, MAX_THREADS = 256 };

typedef void (*potrf_t)(char*, int*, double*, int*, int*);
typedef void (*gelsd_t)(int*, int*, int*, double*, int*, double*, int*, double*, double*, int*, double*, int*, int*, int*);
static potrf_t p_potrf = nullptr;
static gelsd_t p_gelsd = nullptr;

static void sort_doubles(double* v, int64_t n) { std::sort(v, v + n); }

// ---- scratch memory, kept between calls ----------------------------------------------------------------------
struct Work {
    struct Buf { void* p = nullptr; size_t size = 0; };
    Buf d[34], i[5], l[1];
    static void* grow(Buf& b, size_t bytes) {
        if (b.size < bytes) {
            free(b.p);
            b.size = bytes + bytes / 4 + 64;
            b.p = malloc(b.size);
            if (!b.p) abort();
        }
        return b.p;
    }
    double* f64(int id, int64_t n) { return (double*)grow(d[id], sizeof(double) * (size_t)n); }
    int32_t* i32(int id, int64_t n) { return (int32_t*)grow(i[id], sizeof(int32_t) * (size_t)n); }
    int64_t* i64(int id, int64_t n) { return (int64_t*)grow(l[id], sizeof(int64_t) * (size_t)n); }
    ~Work() {
        for (Buf& b : d) free(b.p);
        for (Buf& b : i) free(b.p);
        for (Buf& b : l) free(b.p);
    }
};
// main: buffers of the call; at(v): buffers of initialization v (their numbers do not overlap). Works(w, v) is the
// view of a fit of its own that runs in the place of initialization v.
struct Works {
    Work* pool;
    Work& main;
    explicit Works(Work* p) : pool(p), main(p[0]) {}
    Works(const Works& o, int v) : pool(o.pool + v), main(o.pool[v]) {}
    Work& at(int64_t v) { return pool[v]; }
};

// ---- threads -------------------------------------------------------------------------------------------------
// One pool per process. The steps of a unit fit last some 10 microseconds to a few milliseconds, so a worker spins
// briefly before it sleeps. A caller that finds the pool busy (fits from several Python threads) works alone.
typedef void (*task_t)(void*, int64_t);
struct Pool {
    std::mutex use, m;
    std::condition_variable cv;
    std::atomic<uint64_t> round{0};
    std::atomic<int64_t> next{0};
    std::atomic<int> active{0};
    int64_t n_tasks = 0;
    int want = 0, size = 0;
    task_t fn = nullptr;
    void* arg = nullptr;
    long pid = process_id();

    static void pause() {
#if defined(__x86_64__) && defined(__GNUC__)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }
    void work() { for (int64_t i; (i = next.fetch_add(1)) < n_tasks;) fn(arg, i); }
    void loop(int id, uint64_t seen) {
        for (;;) {
            for (int s = 0; s < 4000 && round.load(std::memory_order_acquire) == seen; s++) pause();
            if (round.load(std::memory_order_acquire) == seen) {
                std::unique_lock<std::mutex> g(m);
                cv.wait(g, [&] { return round.load(std::memory_order_acquire) != seen; });
            }
            seen = round.load(std::memory_order_acquire);
            if (id < want) work();
            active.fetch_sub(1, std::memory_order_release);
        }
    }
    void run(int nt, int64_t n, task_t f, void* a) {
        const int helpers = (int)std::min<int64_t>(std::min<int>(nt, MAX_THREADS), n) - 1;
        while (size < helpers) { const int id = size++; const uint64_t r = round.load(); std::thread(&Pool::loop, this, id, r).detach(); }
        fn = f; arg = a; n_tasks = n; want = helpers;
        next.store(0);
        active.store(size);                             // every worker reports back, also those without a share
        { std::lock_guard<std::mutex> g(m); round.fetch_add(1, std::memory_order_release); }
        cv.notify_all();
        work();
        while (active.load(std::memory_order_acquire) > 0) pause();
    }
};
static std::atomic<Pool*> the_pool{nullptr};

static void pool_run(int nt, int64_t n, task_t f, void* a) {
    Pool* p = the_pool.load();
    if (!p || p->pid != process_id()) {                 // first use, or the child of a fork (it has no threads)
        Pool* q = new Pool;                             // never freed: its threads live as long as the process
        if (the_pool.compare_exchange_strong(p, q)) p = q; else { delete q; p = the_pool.load(); }
    }
    if (!p->use.try_lock()) { for (int64_t i = 0; i < n; i++) f(a, i); return; }
    p->run(nt, n, f, a);
    p->use.unlock();
}

// ---- the kernels, per instruction set -----------------------------------------------------------------------------
struct Table {
    void (*inner_z)(const int64_t*, const double*, const double*, const double*, int64_t, int, int, double*, int);
    void (*design_t_vec)(const int64_t*, const double*, const double*, const double*, int64_t, int, int, double*);
    void (*spline_eval)(const double*, int64_t, const double*, int, const double*, double*, int);
    void (*gram_multi)(const int64_t*, const double*, const int64_t*, const double*, const double*, int64_t, int, int, int,
                       int, double*, double*, double*, int);
    double (*fit_unit)(const int64_t*, const double*, const double*, int64_t, int, int, const double*, const double*,
                       const double*, int, const int64_t*, int, const int64_t*, int, const double*, double, double,
                       const double*, int, int, int, double, int64_t, int64_t, int, int, const double*, int, double*,
                       double*, int64_t*, double*, Work*);
};
namespace base {
#include "kernels.inc"
}
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define MJB_X86 1
#pragma GCC push_options
#pragma GCC target("avx2")
namespace avx2 {
#include "kernels.inc"
}
#pragma GCC pop_options
#pragma GCC push_options
#if __GNUC__ >= 13                  // speed only; older compilers (GCC 8) do not know it in this place
#pragma GCC target("avx512f,avx512dq,avx512vl,avx512bw,prefer-vector-width=512")
#else
#pragma GCC target("avx512f,avx512dq,avx512vl,avx512bw")
#endif
namespace avx512 {
#include "kernels.inc"
}
#pragma GCC pop_options
#endif
static const Table* K_ = &base::table;

// level: highest instruction set to use (0 baseline, 1 AVX2, 2 AVX-512); returns the one chosen
MJB_EXPORT int mjb_init(void* potrf, void* gelsd, int level) {
    p_potrf = (potrf_t)potrf;
    p_gelsd = (gelsd_t)gelsd;
    int isa = 0;
#ifdef MJB_X86
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) isa = 1;
    if (isa && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512bw")) isa = 2;
    isa = std::min(isa, level);
    K_ = isa == 2 ? &avx512::table : isa == 1 ? &avx2::table : &base::table;
#else
    (void)level;
#endif
    return isa;
}
MJB_EXPORT int mjb_limit(int which) { return which == 0 ? MAX_INITS : which == 1 ? MAX_KNOTS : MAX_SLOTS; }

MJB_EXPORT void mjb_inner_z(const int64_t* idx, const double* val, const double* mean, const double* a, int64_t N, int S,
                            int K, double* out, int nt) { K_->inner_z(idx, val, mean, a, N, S, K, out, nt); }
MJB_EXPORT void mjb_design_t_vec(const int64_t* idx, const double* val, const double* mean, const double* r, int64_t N,
                                 int S, int K, double* out) { K_->design_t_vec(idx, val, mean, r, N, S, K, out); }
MJB_EXPORT void mjb_spline_eval(const double* x, int64_t N, const double* t, int k, const double* c, double* out, int nt) {
    K_->spline_eval(x, N, t, k, c, out, nt);
}
MJB_EXPORT void mjb_gram_multi(const int64_t* idx, const double* val, const int64_t* slots, const double* W, const double* U,
                               int64_t N, int S, int A, int K, int V, double* G, double* sw, double* su, int nt) {
    K_->gram_multi(idx, val, slots, W, U, N, S, A, K, V, G, sw, su, nt);
}
MJB_EXPORT double mjb_fit_unit(const int64_t* idx, const double* val, const double* mean, int64_t N, int S, int K,
                               const double* r, const double* sw, const double* A0, int V, const int64_t* feats, int nf,
                               const int64_t* blocks, int D, const double* P, double lam_in, double lam_out,
                               const double* probs, int nq, int n_als, int n_als_prune, double prune_tol, int64_t w0,
                               int64_t w1, int refit_top, int rank_pruned, const double* rr, int nt, double* a, double* t,
                               int64_t* k, double* c) {
    static thread_local Work scratch[MAX_INITS];
    return K_->fit_unit(idx, val, mean, N, S, K, r, sw, A0, V, feats, nf, blocks, D, P, lam_in, lam_out, probs, nq, n_als,
                        n_als_prune, prune_tol, w0, w1, refit_top, rank_pruned, rr, nt, a, t, k, c, scratch);
}

// ---- an empty Python module -----------------------------------------------------------------------------------------
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_ckernels", "C++ kernels (used through ctypes)", -1,
                                    nullptr, nullptr, nullptr, nullptr, nullptr};
PyMODINIT_FUNC PyInit__ckernels(void) { return PyModule_Create(&module); }
