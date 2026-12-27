// The kernels, included once per instruction set by kernels.cpp (inside a namespace of its own).
//
// Every sum is accumulated in the order of mjboost/_numba.py and products are never fused (-ffp-contract=off), so
// the results equal those of the numba kernels bit for bit, for every instruction set and number of threads:
// threads split the work by output cell, by initialization or by row of a row-wise result, never a sum.

template <class F> static void call_task(void* f, int64_t i) { (*static_cast<const F*>(f))(i); }
template <class F> static void parallel(int nt, int64_t n_tasks, const F& f) {
    if (nt <= 1 || n_tasks <= 1) { for (int64_t i = 0; i < n_tasks; i++) f(i); return; }
    pool_run(nt, n_tasks, &call_task<F>, const_cast<void*>(static_cast<const void*>(&f)));
}
// f(first row, end row) over blocks of the rows
template <class F> static void parallel_rows(int nt, int64_t N, const F& f) {
    if (nt <= 1 || N < 4096) { f(0, N); return; }
    parallel(nt, nt, [&](int64_t b) { f(N * b / nt, N * (b + 1) / nt); });
}

// ---- linear algebra ---------------------------------------------------------------------------------------
static bool all_finite(const double* a, int64_t n) {
    for (int64_t i = 0; i < n; i++) if (!std::isfinite(a[i])) return false;
    return true;
}

static void lstsq_or_nan(const double* A, const double* b, int n, double* x) {
    for (int i = 0; i < n; i++) x[i] = NAN;
    if (!all_finite(A, (int64_t)n * n) || !all_finite(b, n)) return;
    int info = 0, one = 1, rank = 0, lwork = -1, iq = 0;
    double q = 0, rcond = -1.0;
    double *F = (double*)malloc(sizeof(double) * n * n), *rhs = (double*)malloc(sizeof(double) * n),
           *s = (double*)malloc(sizeof(double) * n);
    for (int i = 0; i < n; i++) { rhs[i] = b[i]; for (int j = 0; j < n; j++) F[j * n + i] = A[i * n + j]; }
    p_gelsd(&n, &n, &one, F, &n, rhs, &n, s, &rcond, &rank, &q, &lwork, &iq, &info);
    if (info == 0) {
        lwork = (int)q;
        double* work = (double*)malloc(sizeof(double) * (lwork > 1 ? lwork : 1));
        int* iwork = (int*)malloc(sizeof(int) * (iq > 1 ? iq : 1));
        p_gelsd(&n, &n, &one, F, &n, rhs, &n, s, &rcond, &rank, work, &lwork, iwork, &info);
        if (info == 0) for (int i = 0; i < n; i++) x[i] = rhs[i];
        free(work); free(iwork);
    }
    free(F); free(rhs); free(s);
}

// Cholesky solve of an SPD system, least squares where the factorization fails. L, T: n * n scratch.
static void spd_solve(const double* A, const double* b, int n, double* x, double* L, double* T) {
    memcpy(L, A, sizeof(double) * n * n);
    int info = 0;
    char up = 'U';
    p_potrf(&up, &n, L, &n, &info);
    if (info != 0) { lstsq_or_nan(A, b, n, x); return; }
    for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) T[j * n + i] = L[i * n + j];      // T = L transposed
    for (int i = 0; i < n; i++) x[i] = b[i];
    for (int j = 0; j < n; j++) {                       // forward, by columns: the same subtractions per entry, in order
        const double* t = T + (int64_t)j * n;
        const double xj = x[j] = x[j] / t[j];
        for (int i = j + 1; i < n; i++) x[i] -= t[i] * xj;
    }
    for (int i = n - 1; i >= 0; i--) {
        const double* t = T + (int64_t)i * n;
        double s = x[i];
        for (int j = i + 1; j < n; j++) s -= t[j] * x[j];
        x[i] = s / t[i];
    }
}

static double std_of(const double* x, int64_t N) {
    double m = 0.0, acc = 0.0;
    for (int64_t n = 0; n < N; n++) m += x[n];
    m /= (double)N;
    for (int64_t n = 0; n < N; n++) acc += (x[n] - m) * (x[n] - m);
    return std::sqrt(acc / (double)N);
}

// ---- quantile knots -----------------------------------------------------------------------------------------
// Order statistics of finite z without sorting it: a histogram finds the cells that hold the wanted ranks, only
// their members are collected and sorted. rank[i] ascending; out[i] = sorted(z)[rank[i]].
static void order_stats(const double* z, int64_t N, const int64_t* rank, int nr, double* out, Work& w) {
    double lo8[8], hi8[8];
    for (int q = 0; q < 8; q++) lo8[q] = hi8[q] = z[0];
    int64_t n = 0;
    for (; n + 8 <= N; n += 8)
        for (int q = 0; q < 8; q++) {
            lo8[q] = z[n + q] < lo8[q] ? z[n + q] : lo8[q];
            hi8[q] = z[n + q] > hi8[q] ? z[n + q] : hi8[q];
        }
    for (; n < N; n++) { lo8[0] = z[n] < lo8[0] ? z[n] : lo8[0]; hi8[0] = z[n] > hi8[0] ? z[n] : hi8[0]; }
    double lo = lo8[0], hi = hi8[0];
    for (int q = 1; q < 8; q++) { lo = lo8[q] < lo ? lo8[q] : lo; hi = hi8[q] > hi ? hi8[q] : hi; }
    const int M = N >= 16384 ? 4096 : (N >= 2048 ? 1024 : 256);
    double scale = hi > lo ? (double)M / (hi - lo) : 0.0;
    if (!std::isfinite(scale)) scale = 0.0;
    int32_t* cell = w.i32(0, N);
    int32_t count[4097], mark[4096];
    memset(count, 0, sizeof(int32_t) * (M + 1));
    for (int64_t i = 0; i < N; i++) {                   // monotone in z, so cells keep the order
        const int32_t c = (int32_t)((z[i] - lo) * scale);
        cell[i] = c < M ? c : M - 1;
    }
    for (int64_t i = 0; i < N; i++) count[cell[i]]++;
    for (int c = 0; c < M; c++) mark[c] = -1;
    int64_t before[2 * MAX_KNOTS + 2], start[2 * MAX_KNOTS + 3], fill[2 * MAX_KNOTS + 2];         // of the wanted cells
    int which[2 * MAX_KNOTS + 2], nb = 0, c = 0;
    int64_t cum = 0, tot = 0;
    for (int i = 0; i < nr; i++) {
        while (cum + count[c] <= rank[i]) cum += count[c++];
        if (mark[c] < 0) { mark[c] = nb; before[nb] = cum; start[nb] = fill[nb] = tot; tot += count[c]; nb++; }
        which[i] = mark[c];
    }
    start[nb] = tot;
    double* v = w.f64(0, tot);
    for (int64_t i = 0; i < N; i++) { const int32_t b = mark[cell[i]]; if (b >= 0) v[fill[b]++] = z[i]; }
    for (int b = 0; b < nb; b++) sort_doubles(v + start[b], start[b + 1] - start[b]);
    for (int i = 0; i < nr; i++) out[i] = v[start[which[i]] + rank[i] - before[which[i]]];
}

// Clamped cubic knot vector on the unique 'linear' quantiles of z; returns the number of basis functions.
static int quantile_knots(const double* z, int64_t N, const double* probs, int nq, double* t, Work& w) {
    int64_t rank[2 * MAX_KNOTS + 2];
    double val[2 * MAX_KNOTS + 2], qs[MAX_KNOTS], gam[MAX_KNOTS];
    int mode[MAX_KNOTS];
    rank[0] = 0;                                        // probs ascend, so do the ranks
    int nr = 1;
    for (int i = 0; i < nq; i++) {
        const double virt = (double)(N - 1) * probs[i];
        mode[i] = nr;
        if (virt >= (double)(N - 1)) { rank[nr++] = N - 1; gam[i] = -1; continue; }
        const double prev = std::floor(virt);
        gam[i] = virt - prev;
        rank[nr++] = (int64_t)prev;
        rank[nr++] = (int64_t)prev + 1;
    }
    rank[nr++] = N - 1;
    // ranks of neighboring quantiles can interleave by one when N < nq: order them for the search
    int ord[2 * MAX_KNOTS + 2];
    int64_t rs[2 * MAX_KNOTS + 2];
    double vs[2 * MAX_KNOTS + 2];
    for (int i = 0; i < nr; i++) {
        int j = i;
        while (j > 0 && rs[j - 1] > rank[i]) { rs[j] = rs[j - 1]; ord[j] = ord[j - 1]; j--; }
        rs[j] = rank[i]; ord[j] = i;
    }
    order_stats(z, N, rs, nr, vs, w);
    for (int i = 0; i < nr; i++) val[ord[i]] = vs[i];
    for (int i = 0; i < nq; i++) {
        const double lo = val[mode[i]];
        if (gam[i] < 0) { qs[i] = lo; continue; }
        const double hi = val[mode[i] + 1], g = gam[i], diff = hi - lo;
        qs[i] = g >= 0.5 ? hi - diff * (1 - g) : lo + diff * g;
    }
    for (int i = 1; i < nq; i++) {
        const double q = qs[i];
        int j = i;
        while (j > 0 && qs[j - 1] > q) { qs[j] = qs[j - 1]; j--; }
        qs[j] = q;
    }
    int m = 1;
    for (int i = 1; i < nq; i++) if (qs[i] != qs[m - 1]) qs[m++] = qs[i];
    if (m < 2) { qs[0] = val[0] - 0.5; qs[1] = val[nr - 1] + 0.5; m = 2; }
    for (int i = 0; i < 3; i++) { t[i] = qs[0]; t[3 + m + i] = qs[m - 1]; }
    for (int i = 0; i < m; i++) t[3 + i] = qs[i];
    return m + 2;
}

// ---- cubic splines --------------------------------------------------------------------------------------------
struct Cubic {
    const double* t;
    int k, M;
    double lo, hi, inv_h;
    double (*R)[6];
    int32_t tab[1024];

    void init(const double* t_, int k_, int64_t N, double (*R_)[6]) {
        t = t_; k = k_; R = R_;
        for (int l = 3; l < k; l++) {
            R[l][0] = 1.0 / (t[l + 1] - t[l]);
            R[l][1] = 1.0 / (t[l + 1] - t[l - 1]);
            R[l][2] = 1.0 / (t[l + 2] - t[l]);
            R[l][3] = 1.0 / (t[l + 1] - t[l - 2]);
            R[l][4] = 1.0 / (t[l + 2] - t[l - 1]);
            R[l][5] = 1.0 / (t[l + 3] - t[l]);
        }
        lo = t[3]; hi = t[k];
        M = N >= 2048 ? 1024 : (N >= 512 ? 256 : 64);
        const double h = (hi - lo) / M;
        int l = 3;
        for (int c = 0; c < M; c++) {
            const double e = lo + c * h;
            while (l < k - 1 && t[l + 1] <= e) l++;
            tab[c] = l;
        }
        inv_h = hi > lo ? M / (hi - lo) : 0.0;
    }
    inline double clamp(double x) const { x = x > lo ? x : lo; return x < hi ? x : hi; }      // NaN -> lo
    inline int interval(double xv) const {
        const int64_t cell = (int64_t)((xv - lo) * inv_h);
        int l = tab[cell < M ? cell : M - 1];
        while (l > 3 && t[l] > xv) l--;
        while (l < k - 1 && t[l + 1] <= xv) l++;
        return l;
    }
    // the four values c[0..3] and the three weights w[0..2] whose differences give the derivatives
    inline void basis(double xv, int l, double* c, double* w) const {
        const double tm2 = t[l - 2], tm1 = t[l - 1], t0 = t[l], t1 = t[l + 1], t2 = t[l + 2], t3 = t[l + 3];
        const double* q = R[l];
        double v = q[0];
        const double a0 = v * (t1 - xv), a1 = v * (xv - t0);
        v = a0 * q[1];
        const double b0 = v * (t1 - xv);
        double b1 = v * (xv - tm1);
        v = a1 * q[2];
        b1 += v * (t2 - xv);
        const double b2 = v * (xv - t0);
        const double w1 = b0 * q[3], w2 = b1 * q[4], w3 = b2 * q[5];
        c[0] = w1 * (t1 - xv);
        c[1] = w1 * (xv - tm2) + w2 * (t2 - xv);
        c[2] = w2 * (xv - tm1) + w3 * (t3 - xv);
        c[3] = w3 * (xv - t0);
        w[0] = w1; w[1] = w2; w[2] = w3;
    }
};

struct GFit { double* t; int k; double *c, *gz, *dg; };

// Outer P-spline fit of r on z: knots, coefficients, g(z), g'(z). nt > 1 only splits row-wise results.
static void g_step(const double* z, const double* r, const double* sw, int64_t N, double Neff, const double* probs,
                   int nq, double lam_out, GFit& o, Work& w, int nt) {
    double Rt[MAX_KNOTS + 8][6];
    const int k = o.k = quantile_knots(z, N, probs, nq, o.t, w);
    Cubic S;
    S.init(o.t, k, N, Rt);
    int32_t* i0 = w.i32(1, N);
    double *B = w.f64(1, 4 * N), *D = w.f64(2, 4 * N);
    parallel_rows(nt, N, [&](int64_t n0, int64_t n1) {
        for (int64_t n = n0; n < n1; n++) {
            const double x = z[n], xv = S.clamp(x);
            const int l = S.interval(xv);
            double v[3];
            S.basis(xv, l, B + 4 * n, v);
            i0[n] = l - 3;
            double* d = D + 4 * n;
            if (x < S.lo || x > S.hi) d[0] = d[1] = d[2] = d[3] = 0.0;
            else { d[0] = -3 * v[0]; d[1] = 3 * v[0] - 3 * v[1]; d[2] = 3 * v[1] - 3 * v[2]; d[3] = 3 * v[2]; }
        }
    });
    const int kk = k * k;
    double *G = w.f64(3, 4 * (int64_t)k), *g = w.f64(4, k), *A = w.f64(5, kk), *L = w.f64(6, kk), *T = w.f64(7, kk);
    memset(G, 0, sizeof(double) * 4 * k);               // band: G[4 i + d] is the entry (i, i + d)
    memset(g, 0, sizeof(double) * k);
    for (int64_t n = 0; n < N; n++) {
        const double *c = B + 4 * n, s = sw[n], rn = r[n] * s;
        double *gj = g + i0[n], *Gj = G + 4 * i0[n];
        for (int a = 0; a < 4; a++) gj[a] += c[a] * rn;
        for (int b = 0; b < 4; b++) Gj[b] += c[0] * c[b] * s;
        for (int b = 1; b < 4; b++) Gj[4 + b - 1] += c[1] * c[b] * s;
        for (int b = 2; b < 4; b++) Gj[8 + b - 2] += c[2] * c[b] * s;
        Gj[12] += c[3] * c[3] * s;
    }
    memset(A, 0, sizeof(double) * kk);                  // second-difference penalty (integers: exact), k >= 4
    for (int i = 0; i < k - 2; i++) {
        static const double d[3] = {1.0, -2.0, 1.0};
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) A[(i + a) * k + i + b] += d[a] * d[b];
    }
    for (int i = 0; i < k; i++)
        for (int j = 0; j < k; j++) {
            const int lo = i < j ? i : j, d = i < j ? j - i : i - j;
            A[i * k + j] = (d < 4 ? G[4 * lo + d] : 0.0) / Neff + lam_out * A[i * k + j] + (i == j ? 1e-8 : 0.0);
        }
    for (int i = 0; i < k; i++) g[i] /= Neff;
    spd_solve(A, g, k, o.c, L, T);
    parallel_rows(nt, N, [&](int64_t n0, int64_t n1) {
        for (int64_t n = n0; n < n1; n++) {
            const double *b = B + 4 * n, *d = D + 4 * n, *c = o.c + i0[n];
            o.gz[n] = b[0] * c[0] + b[1] * c[1] + b[2] * c[2] + b[3] * c[3];
            o.dg[n] = d[0] * c[0] + d[1] * c[1] + d[2] * c[2] + d[3] * c[3];
        }
    });
}

static void spline_eval(const double* x, int64_t N, const double* t, int k, const double* c, double* out, int nt) {
    double (*Rt)[6] = (double (*)[6])malloc(sizeof(double) * 6 * (k + 1));
    Cubic* S = (Cubic*)malloc(sizeof(Cubic));
    S->init(t, k, N, Rt);
    parallel_rows(nt, N, [&](int64_t n0, int64_t n1) {
        for (int64_t n = n0; n < n1; n++) {
            const double xv = S->clamp(x[n]);
            const int l = S->interval(xv);
            double b[4], v[3];
            S->basis(xv, l, b, v);
            const double* cj = c + l - 3;
            out[n] = b[0] * cj[0] + b[1] * cj[1] + b[2] * cj[2] + b[3] * cj[3];
        }
    });
    free(S); free(Rt);
}

// ---- the inner design (nonzeros idx, val of the uncentered basis, column means) ----------------------------------
struct Design { const int64_t* idx; const double* val; const double* mean; int64_t N; int S, K; };

static void inner_z(const Design& X, const double* a, double* out, int nt) {
    double shift = 0.0;
    for (int j = 0; j < X.K; j++) shift += X.mean[j] * a[j];
    const int S = X.S;
    parallel_rows(nt, X.N, [&](int64_t n0, int64_t n1) {
        for (int64_t n = n0; n < n1; n++) {
            const int64_t* i = X.idx + n * S;
            const double* v = X.val + n * S;
            double acc = 0.0;
            for (int s = 0; s < S; s++) acc += v[s] * a[i[s]];
            out[n] = acc - shift;
        }
    });
}

// inner_z for a that is zero outside the slots `slots` (ascending): the skipped terms are zeros
static void inner_z_slots(const Design& X, const double* a, const int* cols, int nc, const int* slots, int A,
                          double* out, int nt) {
    double shift = 0.0;
    for (int j = 0; j < nc; j++) shift += X.mean[cols[j]] * a[cols[j]];
    const int S = X.S;
    parallel_rows(nt, X.N, [&](int64_t n0, int64_t n1) {
        for (int64_t n = n0; n < n1; n++) {
            const int64_t* i = X.idx + n * S;
            const double* v = X.val + n * S;
            double acc = 0.0;
            for (int s = 0; s < A; s++) acc += v[slots[s]] * a[i[slots[s]]];
            out[n] = acc - shift;
        }
    });
}

#if defined(__GNUC__)
typedef double v8 __attribute__((vector_size(64), aligned(8), may_alias));
typedef double v4 __attribute__((vector_size(32), aligned(8), may_alias));
#endif

// Weighted Grams sum_n W[n, q] b_n b_n' (upper triangle) and sum_n W[n, q] b_n, sum_n U[n, q] b_n over the slots,
// for the output rows of the slots [s0, s1). loc maps a design column to its position among the nc active ones.
static void gram_part(const Design& X, const int* slots, int A, const int* loc, const double* W, const double* U,
                      int V, int64_t nc, double* G, double* sw, double* su, int s0, int s1) {
    int64_t ci[MAX_SLOTS];
    double cv[MAX_SLOTS];
    bool run4[MAX_SLOTS / 4 + 1];
    const int g0 = s0 / 4 * 4;
    for (int64_t n = 0; n < X.N; n++) {
        const int64_t* idx = X.idx + n * X.S;
        const double* val = X.val + n * X.S;
        for (int i = g0; i < A; i++) { ci[i] = loc[idx[slots[i]]]; cv[i] = val[slots[i]]; }
        for (int i = g0; i < A; i += 4) run4[i / 4] = ci[i + 3] == ci[i] + 3;    // a spline: four neighboring columns
        const double *Wn = W + n * V, *Un = U + n * V;
#if defined(__GNUC__)
        if (V == 4) {
            v8 cx[MAX_SLOTS / 2 + 2];
            for (int i = g0; i < A; i += 2)
                cx[i / 2] = (v8){cv[i], cv[i], cv[i], cv[i], cv[i + 1], cv[i + 1], cv[i + 1], cv[i + 1]};
            for (int i = s0; i < s1; i++) {
                const double v = cv[i];
                double *swi = sw + ci[i] * 4, *sui = su + ci[i] * 4, a[4];
                for (int q = 0; q < 4; q++) { a[q] = Wn[q] * v; swi[q] += a[q]; sui[q] += Un[q] * v; }
                const v8 a8 = {a[0], a[1], a[2], a[3], a[0], a[1], a[2], a[3]};
                double* row = G + ci[i] * nc * 4;
                int j = i;
                for (; j & 3; j++) { double* o = row + ci[j] * 4; for (int q = 0; q < 4; q++) o[q] += a[q] * cv[j]; }
                for (; j < A; j += 4) {
                    if (run4[j / 4]) {
                        double* o = row + ci[j] * 4;
                        *(v8*)o += a8 * cx[j / 2];
                        *(v8*)(o + 8) += a8 * cx[j / 2 + 1];
                    } else
                        for (int e = j; e < j + 4; e++) {
                            double* o = row + ci[e] * 4;
                            for (int q = 0; q < 4; q++) o[q] += a[q] * cv[e];
                        }
                }
            }
            continue;
        }
        if (V == 1) {
            for (int i = s0; i < s1; i++) {
                const double v = cv[i], a = Wn[0] * v;
                sw[ci[i]] += a;
                su[ci[i]] += Un[0] * v;
                double* row = G + ci[i] * nc;
                int j = i;
                for (; j & 3; j++) row[ci[j]] += a * cv[j];
                const v4 a4 = {a, a, a, a};
                for (; j < A; j += 4) {
                    if (run4[j / 4]) *(v4*)(row + ci[j]) += a4 * *(const v4*)(cv + j);
                    else for (int e = j; e < j + 4; e++) row[ci[e]] += a * cv[e];
                }
            }
            continue;
        }
#endif
        for (int i = s0; i < s1; i++) {
            const double v = cv[i];
            for (int q = 0; q < V; q++) { sw[ci[i] * V + q] += Wn[q] * v; su[ci[i] * V + q] += Un[q] * v; }
            for (int j = i; j < A; j++) {
                double* o = G + (ci[i] * nc + ci[j]) * V;
                for (int q = 0; q < V; q++) o[q] += Wn[q] * v * cv[j];
            }
        }
    }
}

// All output rows. Threads take whole features (slots of four): two slots of one feature can share a column.
static void gram(const Design& X, const int* slots, int A, const int* loc, const double* W, const double* U, int V,
                 int64_t nc, double* G, double* sw, double* su, int nt) {
    memset(G, 0, sizeof(double) * nc * nc * V);
    memset(sw, 0, sizeof(double) * nc * V);
    memset(su, 0, sizeof(double) * nc * V);
    const int F = A / 4;
    if (nt <= 1 || F < 2 || X.N * F * F < 20000) { gram_part(X, slots, A, loc, W, U, V, nc, G, sw, su, 0, A); return; }
    int cut[MAX_THREADS + 1], parts = nt < F ? nt : F;
    const double all = 0.5 * F * (F + 1);
    int f = 0;
    double done = 0;
    cut[0] = 0;
    for (int p = 1; p <= parts; p++) {                  // feature f costs F - f feature blocks
        while (f < F && (done + 0.5 * (F - f) < all * p / parts || p == parts)) done += F - f++;
        cut[p] = 4 * f;
    }
    parallel(nt, parts, [&](int64_t p) {
        if (cut[p] < cut[p + 1]) gram_part(X, slots, A, loc, W, U, V, nc, G, sw, su, cut[p], cut[p + 1]);
    });
}

// ---- alternating least squares of one unit --------------------------------------------------------------------------
struct Best { double loss; double *a, *t, *c; int k; };

struct Problem {
    const double *P, *rr, *probs;
    const int64_t* blocks;
    double lam_in, lam_out;
    int nq, D, nt;
};

static void cols_slots(const int64_t* feats, int nf, const int64_t* blocks, int* cols, int& nc, int* slots, int& A) {
    nc = A = 0;
    for (int f = 0; f < nf; f++) {
        for (int64_t c = blocks[feats[f]]; c < blocks[feats[f] + 1]; c++) cols[nc++] = (int)c;
        for (int s = 0; s < 4; s++) slots[A++] = (int)feats[f] * 4 + s;
    }
}

// Alternates g-step and Gauss-Newton phi-step for V initializations (rows of A0) on the inputs `feats`, in
// lockstep; per initialization the lowest training loss with its unit goes to `best`.
static void als(const Design& X, const double* r, const double* sw, const double* A0, int V, const int64_t* feats, int nf,
                const Problem& p, int n_iter, Best* best, Works& ws) {
    const int64_t N = X.N;
    const int K = X.K, nt = p.nt;
    const bool by_unit = V > 1;                          // threads over the initializations, or within the only one
    const int in = by_unit ? 1 : nt;
    Work& w = ws.main;
    int *cols = w.i32(2, K), *slots = w.i32(3, X.S), *loc = w.i32(4, K), nc, A;
    cols_slots(feats, nf, p.blocks, cols, nc, slots, A);
    for (int j = 0; j < K; j++) loc[j] = -1;
    for (int i = 0; i < nc; i++) loc[cols[i]] = i;
    double Neff = 0.0;
    for (int64_t n = 0; n < N; n++) Neff += sw[n];
    double *a = w.f64(10, (int64_t)V * K), *z = w.f64(11, V * N), *W = w.f64(12, V * N), *U = w.f64(13, V * N);
    double *gz = w.f64(14, V * N), *dg = w.f64(15, V * N);
    double *G = w.f64(16, (int64_t)nc * nc * V), *SW = w.f64(17, (int64_t)nc * V), *SU = w.f64(18, (int64_t)nc * V);
    double *tt = w.f64(19, V * (p.nq + 6)), *cc = w.f64(20, V * (p.nq + 2));
    bool alive[MAX_INITS];
    double wsum[MAX_INITS], usum[MAX_INITS];
    parallel(by_unit ? nt : 1, V, [&](int64_t v) {
        best[v].loss = INFINITY; best[v].k = 0;
        memset(best[v].a, 0, sizeof(double) * K);
        double *av = a + v * K, *zv = z + v * N;
        memset(av, 0, sizeof(double) * K);
        for (int i = 0; i < nc; i++) av[cols[i]] = A0[v * K + cols[i]];
        inner_z_slots(X, av, cols, nc, slots, A, zv, in);
        const double sd = std_of(zv, N);
        alive[v] = std::isfinite(sd) && sd >= 1e-10;
        if (!alive[v]) return;
        for (int j = 0; j < K; j++) av[j] /= sd;
        for (int64_t n = 0; n < N; n++) zv[n] /= sd;
    });
    for (int it = 0; it < n_iter; it++) {
        const bool last = it == n_iter - 1;
        parallel(by_unit ? nt : 1, V, [&](int64_t v) {
            wsum[v] = usum[v] = 0.0;
            if (!alive[v]) { if (!last) for (int64_t n = 0; n < N; n++) W[n * V + v] = U[n * V + v] = 0.0; return; }
            GFit g = {tt + v * (p.nq + 6), 0, cc + v * (p.nq + 2), gz + v * N, dg + v * N};
            const double* zv = z + v * N;
            g_step(zv, r, sw, N, Neff, p.probs, p.nq, p.lam_out, g, ws.at(v), in);
            double loss = 0.0;
            if (last) {
                for (int64_t n = 0; n < N; n++) { const double e = r[n] - g.gz[n]; loss += sw[n] * (e * e); }
            } else {
                double ws_ = 0.0, us_ = 0.0;
                for (int64_t n = 0; n < N; n++) {
                    const double e = r[n] - g.gz[n], d = g.dg[n];
                    loss += sw[n] * (e * e);
                    const double wn = d * d * sw[n], un = d * (e + d * zv[n]) * sw[n];
                    W[n * V + v] = wn; U[n * V + v] = un;
                    ws_ += wn; us_ += un;
                }
                wsum[v] = ws_; usum[v] = us_;
            }
            loss /= Neff;
            if (loss < best[v].loss) {
                best[v].loss = loss; best[v].k = g.k;
                memcpy(best[v].a, a + v * K, sizeof(double) * K);
                memcpy(best[v].t, g.t, sizeof(double) * (g.k + 4));
                memcpy(best[v].c, g.c, sizeof(double) * g.k);
            }
        });
        bool any = false;
        for (int v = 0; v < V; v++) any = any || alive[v];
        if (last || !any) break;
        gram(X, slots, A, loc, W, U, V, nc, G, SW, SU, nt);
        parallel(by_unit ? nt : 1, V, [&](int64_t v) {
            if (!alive[v]) return;
            Work& y = ws.at(v);
            const int64_t nn = (int64_t)nc * nc;
            double *M = y.f64(21, nn), *rhs = y.f64(22, nc), *as = y.f64(23, nc), *L = y.f64(24, nn), *T = y.f64(25, nn);
            double *mc = y.f64(26, nc), *swv = y.f64(27, nc), *gu = y.f64(28, nn), *av = a + v * K, *zv = z + v * N;
            for (int i = 0; i < nc; i++) { mc[i] = X.mean[cols[i]]; swv[i] = SW[(int64_t)i * V + v]; }
            for (int i = 0; i < nc; i++)                  // the upper triangle of this initialization, mirrored
                for (int j = i; j < nc; j++) gu[(int64_t)i * nc + j] = gu[(int64_t)j * nc + i] = G[((int64_t)i * nc + j) * V + v];
            const double wsv = wsum[v];
            for (int i = 0; i < nc; i++) {
                rhs[i] = (SU[(int64_t)i * V + v] - mc[i] * usum[v]) / Neff;
                const double *Pi = p.P + (int64_t)cols[i] * K, *gi = gu + (int64_t)i * nc, mi = mc[i], si = swv[i];
                double* Mi = M + (int64_t)i * nc;
                for (int j = 0; j < nc; j++) {
                    const double corr = si * mc[j] + mi * swv[j] - wsv * (mi * mc[j]);
                    Mi[j] = (gi[j] - corr) / Neff + p.lam_in * Pi[cols[j]];
                }
            }
            for (int i = 0; i < nc; i++) {
                const double q = p.rr[cols[i]];
                if (q != 0.0) M[(int64_t)i * nc + i] += q * wsv / ((double)N * Neff);
            }
            spd_solve(M, rhs, nc, as, L, T);
            double* full = y.f64(29, K);
            memset(full, 0, sizeof(double) * K);
            for (int i = 0; i < nc; i++) full[cols[i]] = as[i];
            double* zn = y.f64(30, N);
            inner_z_slots(X, full, cols, nc, slots, A, zn, in);
            const double sd = std_of(zn, N);
            if (!std::isfinite(sd) || sd < 1e-10) { alive[v] = false; return; }
            for (int j = 0; j < K; j++) av[j] = full[j] / sd;
            for (int64_t n = 0; n < N; n++) zv[n] = zn[n] / sd;
        });
    }
}

// numpy's pairwise sum for n <= 128, left to right beyond
static double np_sum(const double* a, int n) {
    double res = 0.0;
    if (n < 8 || n > 128) { for (int i = 0; i < n; i++) res += a[i]; return res; }
    double q[8];
    for (int i = 0; i < 8; i++) q[i] = a[i];
    int i = 8;
    for (; i < n - (n % 8); i += 8) for (int j = 0; j < 8; j++) q[j] += a[i + j];
    res = ((q[0] + q[1]) + (q[2] + q[3])) + ((q[4] + q[5]) + (q[6] + q[7]));
    for (; i < n; i++) res += a[i];
    return res;
}

// Variance over the rows of every input's inner function (zero for inputs outside feats: their a is zero)
static void feature_var(const Design& X, const double* a, const int64_t* feats, int nf, int D, double* out, double* zp) {
    for (int p = 0; p < D; p++) out[p] = 0.0;
    for (int f = 0; f < nf; f++) {
        const int64_t s0 = feats[f] * 4;
        for (int64_t n = 0; n < X.N; n++) {
            const int64_t* i = X.idx + n * X.S + s0;
            const double* v = X.val + n * X.S + s0;
            double acc = 0.0;
            for (int s = 0; s < 4; s++) acc += v[s] * a[i[s]];
            zp[n] = acc;
        }
        const double sd = std_of(zp, X.N);
        out[feats[f]] = sd * sd;
    }
}

// inputs of `feats` that carry at least prune_tol of the inner variance; all of them if none or all would go
static int prune(const Design& X, const double* a, const int64_t* feats, int nf, int D, double tol, int64_t* keep, Work& w) {
    int nk = 0;
    if (tol > 0) {
        double *var = w.f64(31, D), *zp = w.f64(32, X.N);
        feature_var(X, a, feats, nf, D, var, zp);
        const double lim = tol * np_sum(var, D);
        for (int f = 0; f < nf; f++) if (var[feats[f]] >= lim) keep[nk++] = feats[f];
        if (nk > 0 && nk < nf) return nk;
    }
    for (int f = 0; f < nf; f++) keep[f] = feats[f];
    return nf;
}

static void copy_best(Best& to, const Best& from, int K) {
    to.loss = from.loss; to.k = from.k;
    memcpy(to.a, from.a, sizeof(double) * K);
    memcpy(to.t, from.t, sizeof(double) * (from.k + 4));
    memcpy(to.c, from.c, sizeof(double) * from.k);
}

// One KA unit from the initializations A0 (rows): see _numba.fit_unit, whose steps and comparisons these are.
static double fit_unit(const Design& X, const double* r, const double* sw, const double* A0, int V, const int64_t* feats,
                       int nf, const Problem& p, int n_als, int n_als_prune, double prune_tol, int64_t w0, int64_t w1,
                       int refit_top, bool rank_pruned, double* o_a, double* o_t, int64_t* o_k, double* o_c, Works& ws) {
    const int K = X.K, nt = p.nq + 6, ncf = p.nq + 2, D = p.D;
    const bool screen = w1 > w0;
    Work& w = ws.main;
    double* mem = w.f64(33, (int64_t)(3 * V) * (K + nt + ncf));
    Best b1[MAX_INITS], rb[MAX_INITS], tmp[MAX_INITS];
    Best* sets[3] = {b1, rb, tmp};
    for (int q = 0; q < 3; q++)
        for (int v = 0; v < V; v++) {
            Best& b = sets[q][v];
            b.a = mem; b.t = mem + K; b.c = mem + K + nt; b.k = 0; b.loss = INFINITY;
            mem += K + nt + ncf;
        }
    Design Xw = X;                                      // the row window of step 1
    if (screen) { Xw.idx += w0 * X.S; Xw.val += w0 * X.S; Xw.N = w1 - w0; }
    const int64_t off = screen ? w0 : 0;
    als(Xw, r + off, sw + off, A0, V, feats, nf, p, n_als, b1, ws);
    double best = INFINITY;
    Best out = {INFINITY, o_a, o_t, o_c, 0};
    copy_best(out, b1[0], K);
    int64_t* keep = w.i64(0, (int64_t)V * D);
    int nk[MAX_INITS];
    if (rank_pruned && screen && refit_top > 0 && refit_top < V) {
        // prune every initialization, score it on all rows with one outer fit, refit the best refit_top of them
        Problem p1 = p;
        p1.nt = 1;
        parallel(p.nt, V, [&](int64_t v) {
            rb[v].loss = INFINITY;
            if (!std::isfinite(b1[v].loss)) return;
            Works sub(ws, (int)v);                      // this thread's own scratch
            nk[v] = prune(Xw, b1[v].a, feats, nf, D, prune_tol, keep + v * D, sub.main);
            als(X, r, sw, b1[v].a, 1, keep + v * D, nk[v], p1, 1, rb + v, sub);
        });
        int order[MAX_INITS];
        for (int v = 0; v < V; v++) {
            int j = v;
            while (j > 0 && rb[order[j - 1]].loss > rb[v].loss) { order[j] = order[j - 1]; j--; }
            order[j] = v;
        }
        bool refit[MAX_INITS] = {false};
        for (int j = 0; j < refit_top; j++) if (std::isfinite(rb[order[j]].loss)) refit[order[j]] = true;
        for (int v = 0; v < V; v++) {
            if (!std::isfinite(rb[v].loss)) continue;
            if (refit[v]) {
                als(X, r, sw, b1[v].a, 1, keep + v * D, nk[v], p, n_als_prune, tmp + v, ws);
                if (std::isfinite(tmp[v].loss) && tmp[v].loss < rb[v].loss) copy_best(rb[v], tmp[v], K);
            }
            if (rb[v].loss < best) { best = rb[v].loss; copy_best(out, rb[v], K); }
        }
        *o_k = out.k;
        return best;
    }
    bool use[MAX_INITS];
    for (int v = 0; v < V; v++) use[v] = true;
    if (refit_top > 0 && refit_top < V && !rank_pruned) {
        int order[MAX_INITS];
        for (int v = 0; v < V; v++) {
            int j = v;
            while (j > 0 && b1[order[j - 1]].loss > b1[v].loss) { order[j] = order[j - 1]; j--; }
            order[j] = v;
        }
        for (int j = refit_top; j < V; j++) use[order[j]] = false;
    }
    Problem p1 = p;
    p1.nt = 1;
    bool done[MAX_INITS] = {false};
    parallel(p.nt, V, [&](int64_t v) {
        if (!std::isfinite(b1[v].loss) || !use[v]) return;
        Works sub(ws, (int)v);
        nk[v] = prune(Xw, b1[v].a, feats, nf, D, prune_tol, keep + v * D, sub.main);
        if (nk[v] < nf || screen) {
            als(X, r, sw, b1[v].a, 1, keep + v * D, nk[v], p1, n_als_prune, tmp + v, sub);
            done[v] = true;
        }
    });
    for (int v = 0; v < V; v++) {
        if (!std::isfinite(b1[v].loss) || !use[v]) continue;
        const Best& b = done[v] ? tmp[v] : b1[v];
        if (std::isfinite(b.loss) && b.loss < best) { best = b.loss; copy_best(out, b, K); }
    }
    *o_k = out.k;
    return best;
}

// ---- plain-argument entry points ----------------------------------------------------------------------------------------
static void api_inner_z(const int64_t* idx, const double* val, const double* mean, const double* a, int64_t N, int S, int K,
                        double* out, int nt) {
    const Design X = {idx, val, mean, N, S, K};
    inner_z(X, a, out, nt);
}

// Bc' r for the centered inner design
static void api_design_t_vec(const int64_t* idx, const double* val, const double* mean, const double* r, int64_t N, int S,
                             int K, double* out) {
    double tot = 0.0;
    memset(out, 0, sizeof(double) * K);
    for (int64_t n = 0; n < N; n++) {
        const double rn = r[n];
        tot += rn;
        for (int s = 0; s < S; s++) out[idx[n * S + s]] += val[n * S + s] * rn;
    }
    for (int j = 0; j < K; j++) out[j] -= mean[j] * tot;
}

static void api_gram_multi(const int64_t* idx, const double* val, const int64_t* slots, const double* W, const double* U,
                           int64_t N, int S, int A, int K, int V, double* G, double* sw, double* su, int nt) {
    const Design X = {idx, val, nullptr, N, S, K};
    int* buf = (int*)malloc(sizeof(int) * (A + K));
    for (int i = 0; i < A; i++) buf[i] = (int)slots[i];
    for (int j = 0; j < K; j++) buf[A + j] = j;
    gram(X, buf, A, buf + A, W, U, V, K, G, sw, su, nt);
    free(buf);
}

static double api_fit_unit(const int64_t* idx, const double* val, const double* mean, int64_t N, int S, int K, const double* r,
                           const double* sw, const double* A0, int V, const int64_t* feats, int nf, const int64_t* blocks,
                           int D, const double* P, double lam_in, double lam_out, const double* probs, int nq, int n_als,
                           int n_als_prune, double prune_tol, int64_t w0, int64_t w1, int refit_top, int rank_pruned,
                           const double* rr, int nt, double* a, double* t, int64_t* k, double* c, Work* scratch) {
    const Design X = {idx, val, mean, N, S, K};
    const Problem p = {P, rr, probs, blocks, lam_in, lam_out, nq, D, nt};
    Works ws(scratch);
    return fit_unit(X, r, sw, A0, V, feats, nf, p, n_als, n_als_prune, prune_tol, w0, w1, refit_top, rank_pruned != 0, a, t, k,
                    c, ws);
}

static const Table table = {api_inner_z, api_design_t_vec, spline_eval, api_gram_multi, api_fit_unit};
