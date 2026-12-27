"""
Compiled (numba) kernels of KAUnitBoost's sparse_gram path. A KA unit's alternating least
squares runs as one call per set of initializations instead of thousands of small numpy calls:
quantile knots of z, outer B-spline rows and banded GᵀG (g-step), the φ-step normal equations
from the nonzeros of the inner design (centering added back as a rank-2 correction), and the
Cholesky solves. The operations are those of kaunit_boost (_als, _fit_g_rows, _sp_normal,
_quantile_interior, _solve_pd); sums are accumulated in a different order, so results agree
with the numpy path to rounding.
"""
import numpy as np
from numba import njit, objmode


@njit(cache=True)
def _lstsq_or_nan(A, b):
    """Least squares; NaN when LAPACK's SVD does not converge (e.g. non-finite A). The NaN makes
    the caller's loss non-finite, so that initialization counts as failed (as other degenerate
    fits already do) instead of aborting the whole fit."""
    try:
        return np.linalg.lstsq(A, b)[0]
    except Exception:
        return np.full(b.size, np.nan)


@njit(cache=True)
def spd_solve(A, b):
    """Cholesky solve of an SPD system; least squares where the factorization fails."""
    try:
        L = np.linalg.cholesky(A)
    except Exception:
        return _lstsq_or_nan(A, b)
    n = b.size
    y = np.empty(n)
    for i in range(n):
        s = b[i]
        for j in range(i):
            s -= L[i, j] * y[j]
        y[i] = s / L[i, i]
    x = np.empty(n)
    for i in range(n - 1, -1, -1):
        s = y[i]
        for j in range(i + 1, n):
            s -= L[j, i] * x[j]
        x[i] = s / L[i, i]
    return x


@njit(cache=True)
def diff_penalty(k):
    if k <= 2:
        return np.eye(k)
    D = np.zeros((k - 2, k))
    for i in range(k - 2):
        D[i, i], D[i, i + 1], D[i, i + 2] = 1.0, -2.0, 1.0
    return D.T @ D


@njit(cache=True)
def quantile_knots(z, probs, deg):
    """Clamped knot vector on the unique quantiles of z (numpy's 'linear' quantile rule),
    as _Basis1D(z, n_knots); returns the knots and the number of basis functions. The sort is
    numpy's (vectorized, ~10x numba's) through objmode; the order statistics are the same."""
    with objmode(zs="float64[:]"):
        zs = np.sort(z)
    n = zs.size
    nq = probs.size
    q = np.empty(nq)
    for i in range(nq):
        virt = (n - 1) * probs[i]
        if virt >= n - 1:
            q[i] = zs[n - 1]
            continue
        if virt < 0:
            q[i] = zs[0]
            continue
        prev = np.floor(virt)
        ip = int(prev)
        lo, hi = zs[ip], zs[ip + 1]
        gamma = virt - prev
        diff = hi - lo
        q[i] = hi - diff * (1 - gamma) if gamma >= 0.5 else lo + diff * gamma
    qs = np.sort(q)
    m = 1
    for i in range(1, nq):
        if qs[i] != qs[m - 1]:
            qs[m] = qs[i]
            m += 1
    if m < 2:
        qs[0], qs[1] = zs[0] - 0.5, zs[n - 1] + 0.5
        m = 2
    t = np.empty(m + 2 * deg)
    t[:deg] = qs[0]
    t[deg:deg + m] = qs[:m]
    t[deg + m:] = qs[m - 1]
    return t, m + deg - 1


@njit(cache=True)
def bspl_rows(x, t, k, nb):
    """First nonzero index, the k + 1 nonzero B-spline values and first derivatives at every
    x clamped to [t_k, t_nb] (scipy's _deBoor_D recurrences; derivatives zero outside)."""
    N = x.shape[0]
    i0 = np.empty(N, np.int64)
    B = np.empty((N, k + 1))
    dB = np.empty((N, k + 1))
    h = np.empty(k + 1)
    hh = np.empty(k + 1)
    lo, hi = t[k], t[nb]
    for n in range(N):
        xv = min(max(x[n], lo), hi)
        ell = np.searchsorted(t, xv, side="right") - 1
        if ell > nb - 1:
            ell = nb - 1
        if ell < k:
            ell = k
        h[0] = 1.0
        for j in range(1, k + 1):
            if j == k:
                for q in range(j):
                    hh[q] = h[q]
                dB[n, 0] = 0.0
                for q in range(1, j + 1):
                    xb, xa = t[ell + q], t[ell + q - j]
                    if xb == xa:
                        dB[n, q] = 0.0
                        continue
                    w = j * hh[q - 1] / (xb - xa)
                    dB[n, q - 1] -= w
                    dB[n, q] = w
            for q in range(j):
                hh[q] = h[q]
            h[0] = 0.0
            for q in range(1, j + 1):
                xb, xa = t[ell + q], t[ell + q - j]
                if xb == xa:
                    h[q] = 0.0
                    continue
                w = hh[q - 1] / (xb - xa)
                h[q - 1] += w * (xb - xv)
                h[q] = w * (xv - xa)
        for q in range(k + 1):
            B[n, q] = h[q]
        if x[n] < lo or x[n] > hi:
            for q in range(k + 1):
                dB[n, q] = 0.0
        i0[n] = ell - k
    return i0, B, dB


@njit(cache=True)
def rows_gram(i0, B, r, nb):
    """Banded Gram GᵀG (upper triangle) and Gᵀr of a B-spline design given by its nonzeros."""
    G = np.zeros((nb, nb))
    g = np.zeros(nb)
    d1 = B.shape[1]
    for n in range(B.shape[0]):
        for a in range(d1):
            ia = i0[n] + a
            g[ia] += B[n, a] * r[n]
            for b in range(a, d1):
                G[ia, i0[n] + b] += B[n, a] * B[n, b]
    return G, g


@njit(cache=True)
def rows_apply(i0, B, c):
    out = np.empty(B.shape[0])
    for n in range(B.shape[0]):
        acc = 0.0
        for a in range(B.shape[1]):
            acc += B[n, a] * c[i0[n] + a]
        out[n] = acc
    return out


@njit(cache=True)
def _cubic_tables(t, k):
    """Reciprocals 1 / (t[l + q] - t[l + q - j]) of the cubic de Boor recurrences for the
    intervals l = 3 .. k - 1 (nonzero width by construction of the knots)."""
    R = np.zeros((t.size, 6))
    for l in range(3, k):
        R[l, 0] = 1.0 / (t[l + 1] - t[l])
        R[l, 1] = 1.0 / (t[l + 1] - t[l - 1])
        R[l, 2] = 1.0 / (t[l + 2] - t[l])
        R[l, 3] = 1.0 / (t[l + 1] - t[l - 2])
        R[l, 4] = 1.0 / (t[l + 2] - t[l - 1])
        R[l, 5] = 1.0 / (t[l + 3] - t[l])
    return R


@njit(cache=True)
def _interval_table(t, k, M):
    """For M equal cells of [t_3, t_k]: the knot interval (3 .. k - 1) holding each cell's left
    edge. A lookup plus a short scan then finds the interval of any x in the range — the same
    index as searchsorted(t, x, 'right') - 1 clipped to 3 .. k - 1, without a binary search."""
    lo, hi = t[3], t[k]
    tab = np.empty(M, np.int64)
    h = (hi - lo) / M
    l = 3
    for c in range(M):
        e = lo + c * h
        while l < k - 1 and t[l + 1] <= e:
            l += 1
        tab[c] = l
    return tab, (M / (hi - lo) if hi > lo else 0.0)


@njit(cache=True)
def g_step(z, r, sw, probs, lam_out, deg):
    """Outer P-spline fit of r on z (cubic) with row weights sw (all ones: the unweighted fit, bit for
    bit; the normalization is by the weight sum): knots, coefficients, g(z) and g'(z). One pass
    computes the four nonzero basis values and derivatives of a row (unrolled de Boor
    recurrences with per-interval reciprocals; the knot interval from a lookup table) and adds
    them to the banded GᵀG and Gᵀr."""
    if deg != 3:
        raise ValueError("g_step is written for cubic splines")
    t, k = quantile_knots(z, probs, 3)
    N = z.size
    R = _cubic_tables(t, k)
    lo, hi = t[3], t[k]
    M = 1024 if N >= 2048 else (256 if N >= 512 else 64)      # the table costs M steps to build
    tab, inv_h = _interval_table(t, k, M)
    i0 = np.empty(N, np.int64)
    B = np.empty((N, 4))
    dB = np.empty((N, 4))
    G = np.zeros((k, k))
    g = np.zeros(k)
    Neff = 0.0
    for n in range(N):
        Neff += sw[n]
    for n in range(N):
        x = z[n]
        xv = min(max(x, lo), hi)
        cell = int((xv - lo) * inv_h)
        l = tab[cell if cell < M else M - 1]
        while l > 3 and t[l] > xv:
            l -= 1
        while l < k - 1 and t[l + 1] <= xv:
            l += 1
        tm2, tm1, t0, t1, t2, t3 = t[l - 2], t[l - 1], t[l], t[l + 1], t[l + 2], t[l + 3]
        w = R[l, 0]
        a0 = w * (t1 - xv)
        a1 = w * (xv - t0)
        w = a0 * R[l, 1]
        b0 = w * (t1 - xv)
        b1 = w * (xv - tm1)
        w = a1 * R[l, 2]
        b1 += w * (t2 - xv)
        b2 = w * (xv - t0)
        w1, w2, w3 = b0 * R[l, 3], b1 * R[l, 4], b2 * R[l, 5]
        c0 = w1 * (t1 - xv)
        c1 = w1 * (xv - tm2) + w2 * (t2 - xv)
        c2 = w2 * (xv - tm1) + w3 * (t3 - xv)
        c3 = w3 * (xv - t0)
        j = l - 3
        i0[n] = j
        B[n, 0], B[n, 1], B[n, 2], B[n, 3] = c0, c1, c2, c3
        if x < lo or x > hi:
            dB[n, 0] = dB[n, 1] = dB[n, 2] = dB[n, 3] = 0.0
        else:
            dB[n, 0], dB[n, 1], dB[n, 2], dB[n, 3] = -3 * w1, 3 * w1 - 3 * w2, 3 * w2 - 3 * w3, 3 * w3
        s_n = sw[n]
        rn = r[n] * s_n
        g[j] += c0 * rn
        g[j + 1] += c1 * rn
        g[j + 2] += c2 * rn
        g[j + 3] += c3 * rn
        G[j, j] += c0 * c0 * s_n
        G[j, j + 1] += c0 * c1 * s_n
        G[j, j + 2] += c0 * c2 * s_n
        G[j, j + 3] += c0 * c3 * s_n
        G[j + 1, j + 1] += c1 * c1 * s_n
        G[j + 1, j + 2] += c1 * c2 * s_n
        G[j + 1, j + 3] += c1 * c3 * s_n
        G[j + 2, j + 2] += c2 * c2 * s_n
        G[j + 2, j + 3] += c2 * c3 * s_n
        G[j + 3, j + 3] += c3 * c3 * s_n
    S = diff_penalty(k)
    A = np.empty((k, k))
    for i in range(k):
        for jj in range(k):
            gij = G[i, jj] if i <= jj else G[jj, i]
            A[i, jj] = gij / Neff + lam_out * S[i, jj] + (1e-8 if i == jj else 0.0)
    c = spd_solve(A, g / Neff)
    gz = np.empty(N)
    dg = np.empty(N)
    for n in range(N):
        j = i0[n]
        gz[n] = B[n, 0] * c[j] + B[n, 1] * c[j + 1] + B[n, 2] * c[j + 2] + B[n, 3] * c[j + 3]
        dg[n] = dB[n, 0] * c[j] + dB[n, 1] * c[j + 1] + dB[n, 2] * c[j + 2] + dB[n, 3] * c[j + 3]
    return t, k, c, gz, dg


@njit(cache=True)
def spline_eval(x, t, k, c):
    """Cubic spline Σ_j c_j B_j(x) with constant extrapolation (x clamped to [t_3, t_k])."""
    R = _cubic_tables(t, k)
    lo, hi = t[3], t[k]
    M = 1024 if x.size >= 2048 else (256 if x.size >= 512 else 64)
    tab, inv_h = _interval_table(t, k, M)
    out = np.empty(x.size)
    for n in range(x.size):
        xv = min(max(x[n], lo), hi)
        cell = int((xv - lo) * inv_h)
        l = tab[cell if cell < M else M - 1]
        while l > 3 and t[l] > xv:
            l -= 1
        while l < k - 1 and t[l + 1] <= xv:
            l += 1
        tm2, tm1, t0, t1, t2, t3 = t[l - 2], t[l - 1], t[l], t[l + 1], t[l + 2], t[l + 3]
        w = R[l, 0]
        a0 = w * (t1 - xv)
        a1 = w * (xv - t0)
        w = a0 * R[l, 1]
        b0 = w * (t1 - xv)
        b1 = w * (xv - tm1)
        w = a1 * R[l, 2]
        b1 += w * (t2 - xv)
        b2 = w * (xv - t0)
        w1, w2, w3 = b0 * R[l, 3], b1 * R[l, 4], b2 * R[l, 5]
        j = l - 3
        out[n] = (w1 * (t1 - xv) * c[j] + (w1 * (xv - tm2) + w2 * (t2 - xv)) * c[j + 1]
                  + (w2 * (xv - tm1) + w3 * (t3 - xv)) * c[j + 2] + w3 * (xv - t0) * c[j + 3])
    return out


@njit(cache=True)
def design_t_vec(idx, val, mean, r):
    """Bcᵀ r for the centered inner design, from the nonzeros of the uncentered one."""
    out = np.zeros(mean.size)
    tot = 0.0
    for n in range(idx.shape[0]):
        rn = r[n]
        tot += rn
        for s in range(idx.shape[1]):
            out[idx[n, s]] += val[n, s] * rn
    for j in range(mean.size):
        out[j] -= mean[j] * tot
    return out


@njit(cache=True)
def inner_z(idx, val, mean, a):
    """Centered inner projection z = Bc a from the nonzeros of the uncentered design."""
    out = np.empty(idx.shape[0])
    shift = 0.0
    for j in range(a.size):
        shift += mean[j] * a[j]
    for n in range(idx.shape[0]):
        acc = 0.0
        for s in range(idx.shape[1]):
            acc += val[n, s] * a[idx[n, s]]
        out[n] = acc - shift
    return out


@njit(cache=True)
def _std(x):
    m = x.mean()
    acc = 0.0
    for v in x:
        acc += (v - m) * (v - m)
    return np.sqrt(acc / x.size)


@njit(cache=True)
def gram_multi(idx, val, slots, W, U, K):
    """Uncentered weighted Grams Σ_n W[n, q] b_n b_nᵀ (upper triangle) and Σ_n W[n, q] b_n,
    Σ_n U[n, q] b_n for every column q of W, U over the given nonzero slots, in one pass over
    the rows. The four-vector case (a unit's initializations) and the one-vector case are
    unrolled; every case performs the same operations in the same order."""
    V = W.shape[1]
    G = np.zeros(K * K * V)
    sw = np.zeros((K, V))
    su = np.zeros((K, V))
    wv = np.empty(V)
    A = slots.shape[0]
    ci = np.empty(A, np.int64)
    cv = np.empty(A)
    for n in range(idx.shape[0]):
        for ii in range(A):
            ci[ii] = idx[n, slots[ii]]
            cv[ii] = val[n, slots[ii]]
        for ii in range(A):
            i = ci[ii]
            v = cv[ii]
            for q in range(V):
                sw[i, q] += W[n, q] * v
                su[i, q] += U[n, q] * v
                wv[q] = W[n, q] * v
            base = i * K
            if V == 4:
                a0, a1, a2, a3 = wv[0], wv[1], wv[2], wv[3]
                for jj in range(ii, A):
                    vt = cv[jj]
                    o = (base + ci[jj]) * 4
                    G[o] += a0 * vt
                    G[o + 1] += a1 * vt
                    G[o + 2] += a2 * vt
                    G[o + 3] += a3 * vt
            elif V == 1:
                a0 = wv[0]
                for jj in range(ii, A):
                    G[base + ci[jj]] += a0 * cv[jj]
            else:
                for jj in range(ii, A):
                    vt = cv[jj]
                    o = (base + ci[jj]) * V
                    for q in range(V):
                        G[o + q] += wv[q] * vt
    return G.reshape(K, K, V), sw, su


@njit(cache=True)
def gram_local(idx, val, slots, loc, W, U, nc):
    """gram_multi on the active columns only: loc maps a design column to its position among
    them, so the sums live in (nc, nc, V) arrays. Same operations and order per cell."""
    V = W.shape[1]
    G = np.zeros(nc * nc * V)
    sw = np.zeros((nc, V))
    su = np.zeros((nc, V))
    wv = np.empty(V)
    A = slots.shape[0]
    ci = np.empty(A, np.int64)
    cv = np.empty(A)
    for n in range(idx.shape[0]):
        for ii in range(A):
            ci[ii] = loc[idx[n, slots[ii]]]
            cv[ii] = val[n, slots[ii]]
        for ii in range(A):
            i = ci[ii]
            v = cv[ii]
            for q in range(V):
                sw[i, q] += W[n, q] * v
                su[i, q] += U[n, q] * v
                wv[q] = W[n, q] * v
            base = i * nc
            if V == 4:
                a0, a1, a2, a3 = wv[0], wv[1], wv[2], wv[3]
                for jj in range(ii, A):
                    vt = cv[jj]
                    o = (base + ci[jj]) * 4
                    G[o] += a0 * vt
                    G[o + 1] += a1 * vt
                    G[o + 2] += a2 * vt
                    G[o + 3] += a3 * vt
            elif V == 1:
                a0 = wv[0]
                for jj in range(ii, A):
                    G[base + ci[jj]] += a0 * cv[jj]
            else:
                for jj in range(ii, A):
                    vt = cv[jj]
                    o = (base + ci[jj]) * V
                    for q in range(V):
                        G[o + q] += wv[q] * vt
    return G.reshape(nc, nc, V), sw, su


@njit(cache=True)
def als(idx, val, mean, r, sw, A0, cols, slots, P, lam_in, lam_out, probs, n_iter, deg, rr):
    """Alternating g-step / Gauss–Newton φ-step for V initializations (rows of A0) on the
    columns `cols` (nonzero slots `slots`) with inner penalty P (all columns), advanced in
    lockstep. rr (all columns): categorical m-estimate ridge, rr[c] rows of the average weight
    added to the diagonal of column c (zero for spline columns, which then are unchanged). Returns, per initialization, the best training loss (inf if none) with its inner
    coefficients, outer knots (padded), number of outer basis functions and outer coefficients
    (padded)."""
    N = r.size
    Neff = 0.0
    for n in range(N):
        Neff += sw[n]
    V, K = A0.shape
    nc = cols.size
    nq = probs.size
    loc = np.full(K, -1, np.int64)
    for ii in range(nc):
        loc[cols[ii]] = ii
    best_loss = np.full(V, np.inf)
    best_a = np.zeros((V, K))
    best_t = np.zeros((V, nq + 2 * deg))
    best_k = np.zeros(V, np.int64)
    best_c = np.zeros((V, nq + deg - 1))
    a = np.zeros((V, K))
    z = np.zeros((V, N))
    alive = np.ones(V, np.bool_)
    for v in range(V):
        for j in cols:
            a[v, j] = A0[v, j]
        zv = inner_z(idx, val, mean, a[v])
        sd = _std(zv)
        if not np.isfinite(sd) or sd < 1e-10:
            alive[v] = False
            continue
        a[v] /= sd
        z[v] = zv / sd
    W = np.zeros((N, V))
    U = np.zeros((N, V))
    for it in range(n_iter):
        last = it == n_iter - 1
        for v in range(V):
            if not alive[v]:
                continue
            t, k, c, gz, dg = g_step(z[v], r, sw, probs, lam_out, deg)
            loss = 0.0
            for n in range(N):
                loss += sw[n] * (r[n] - gz[n]) ** 2
            loss /= Neff
            if loss < best_loss[v]:
                best_loss[v] = loss
                best_a[v] = a[v]
                best_t[v, :t.size] = t
                best_k[v] = k
                best_c[v, :k] = c
            if not last:
                for n in range(N):
                    W[n, v] = dg[n] * dg[n] * sw[n]
                    U[n, v] = dg[n] * (r[n] - gz[n] + dg[n] * z[v, n]) * sw[n]
        if last or not alive.any():
            break
        G3, SW, SU = gram_local(idx, val, slots, loc, W, U, nc)
        for v in range(V):
            if not alive[v]:
                continue
            wsum, usum = W[:, v].sum(), U[:, v].sum()
            A = np.empty((nc, nc))
            rhs = np.empty(nc)
            for ii in range(nc):
                ci = cols[ii]
                rhs[ii] = (SU[ii, v] - mean[ci] * usum) / Neff
                for jj in range(nc):
                    cj = cols[jj]
                    gij = G3[ii, jj, v] if ii <= jj else G3[jj, ii, v]
                    corr = SW[ii, v] * mean[cj] + mean[ci] * SW[jj, v] - wsum * (mean[ci] * mean[cj])
                    A[ii, jj] = (gij - corr) / Neff + lam_in * P[ci, cj]
            for ii in range(nc):
                if rr[cols[ii]] != 0.0:
                    A[ii, ii] += rr[cols[ii]] * wsum / (N * Neff)
            a_s = spd_solve(A, rhs)
            a_full = np.zeros(K)
            for ii in range(nc):
                a_full[cols[ii]] = a_s[ii]
            zn = inner_z(idx, val, mean, a_full)
            sd = _std(zn)
            if not np.isfinite(sd) or sd < 1e-10:
                alive[v] = False
                continue
            a[v] = a_full / sd
            z[v] = zn / sd
    return best_loss, best_a, best_t, best_k, best_c


@njit(cache=True)
def _np_sum(a, n):
    """Sum of a[:n] in the order of numpy's pairwise summation for n <= 128 (so that thresholds
    computed from it match the numpy path bit for bit); plain left-to-right sum beyond."""
    if n < 8 or n > 128:
        res = 0.0
        for i in range(n):
            res += a[i]
        return res
    r0, r1, r2, r3 = a[0], a[1], a[2], a[3]
    r4, r5, r6, r7 = a[4], a[5], a[6], a[7]
    i = 8
    while i < n - (n % 8):
        r0 += a[i]
        r1 += a[i + 1]
        r2 += a[i + 2]
        r3 += a[i + 3]
        r4 += a[i + 4]
        r5 += a[i + 5]
        r6 += a[i + 6]
        r7 += a[i + 7]
        i += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        res += a[i]
        i += 1
    return res


@njit(cache=True)
def _cols_slots(feats, blocks, width):
    nc = 0
    for p in feats:
        nc += blocks[p + 1] - blocks[p]
    cols = np.empty(nc, np.int64)
    slots = np.empty(feats.size * width, np.int64)
    j = 0
    for ii in range(feats.size):
        p = feats[ii]
        for c in range(blocks[p], blocks[p + 1]):
            cols[j] = c
            j += 1
        for w in range(width):
            slots[ii * width + w] = p * width + w
    return cols, slots


@njit(cache=True)
def fit_unit(idx, val, mean, r, sw, A0, feats, blocks, P, lam_in, lam_out, probs, n_als, n_als_prune, prune_tol,
             w0, w1, deg, refit_top, rank_pruned, rr):
    """One KA unit from the initializations A0 (rows) on the features `feats`:
      1. ALS of every initialization in lockstep — on the training rows w0:w1 when w1 > w0
         (row window), otherwise on all rows;
      2. per initialization, support pruning: features carrying < prune_tol of the inner variance
         are dropped (kept as they are if none or all would go);
      3. refit by ALS on the kept features, all rows — when features were dropped, and always
         after a row window;
    and the candidate with the lowest training loss (first on ties). refit_top > 0 carries only
    the refit_top initializations with the lowest step-1 loss into steps 2-3. With rank_pruned,
    refit_top acts only when a row window is used: every initialization is pruned and then scored
    on all rows (one outer fit with its window-fitted inner functions); only the refit_top best of
    those are refit, the others stay in the comparison as scored. Without a window every
    initialization is pruned and refit as usual. Returns (loss, a, t, k, c); loss = inf if no
    initialization gave a unit."""
    V, K = A0.shape
    D = blocks.size - 1
    width = idx.shape[1] // D
    screen = w1 > w0
    cols, slots = _cols_slots(feats, blocks, width)
    if screen:
        bl, ba, bt, bk, bc = als(idx[w0:w1], val[w0:w1], mean, r[w0:w1], sw[w0:w1], A0, cols, slots, P,
                                 lam_in, lam_out, probs, n_als, deg, rr)
    else:
        bl, ba, bt, bk, bc = als(idx, val, mean, r, sw, A0, cols, slots, P, lam_in, lam_out, probs, n_als, deg, rr)
    best = np.inf
    o_a, o_t, o_k, o_c = ba[0].copy(), bt[0].copy(), bk[0], bc[0].copy()
    if rank_pruned and screen and 0 < refit_top < V:
        keepm = np.zeros((V, D), np.bool_)
        need = np.zeros(V, np.bool_)
        rl = np.full(V, np.inf)
        ra, rt, rk, rc = ba.copy(), bt.copy(), bk.copy(), bc.copy()
        for v in range(V):
            if not np.isfinite(bl[v]):
                continue
            for p in feats:
                keepm[v, p] = True
            nk = feats.size
            if prune_tol > 0:
                if screen:
                    var = feature_var(idx[w0:w1], val[w0:w1], ba[v], width, D)
                else:
                    var = feature_var(idx, val, ba[v], width, D)
                lim = prune_tol * _np_sum(var, D)
                nk = 0
                for p in feats:
                    if var[p] >= lim:
                        nk += 1
                if 0 < nk < feats.size:
                    for p in feats:
                        keepm[v, p] = var[p] >= lim
                else:
                    nk = feats.size
            need[v] = nk < feats.size or screen
            if need[v]:
                keep = np.empty(nk, np.int64)
                j = 0
                for p in feats:
                    if keepm[v, p]:
                        keep[j] = p
                        j += 1
                c2, s2 = _cols_slots(keep, blocks, width)
                l1, a1, t1, k1, cc1 = als(idx, val, mean, r, sw, ba[v:v + 1], c2, s2, P, lam_in, lam_out, probs, 1, deg, rr)
                rl[v] = l1[0]
                ra[v], rt[v], rk[v], rc[v] = a1[0], t1[0], k1[0], cc1[0]
            else:
                rl[v] = bl[v]
        order = np.argsort(np.where(need, rl, np.inf), kind="mergesort")
        refit = np.zeros(V, np.bool_)
        for j in range(refit_top):
            if need[order[j]] and np.isfinite(rl[order[j]]):
                refit[order[j]] = True
        for v in range(V):
            if not np.isfinite(rl[v]):
                continue
            if refit[v]:
                nk = 0
                for p in feats:
                    if keepm[v, p]:
                        nk += 1
                keep = np.empty(nk, np.int64)
                j = 0
                for p in feats:
                    if keepm[v, p]:
                        keep[j] = p
                        j += 1
                c2, s2 = _cols_slots(keep, blocks, width)
                l2, a2, t2, k2, cc2 = als(idx, val, mean, r, sw, ba[v:v + 1], c2, s2, P, lam_in, lam_out, probs,
                                          n_als_prune, deg, rr)
                if np.isfinite(l2[0]) and l2[0] < rl[v]:
                    rl[v] = l2[0]
                    ra[v], rt[v], rk[v], rc[v] = a2[0], t2[0], k2[0], cc2[0]
            if rl[v] < best:
                best = rl[v]
                o_a, o_t, o_k, o_c = ra[v].copy(), rt[v].copy(), rk[v], rc[v].copy()
        return best, o_a, o_t, o_k, o_c
    use = np.ones(V, np.bool_)
    if 0 < refit_top < V and not rank_pruned:
        order = np.argsort(bl, kind="mergesort")          # stable: ties keep the order of the initializations
        for j in range(refit_top, V):
            use[order[j]] = False
    for v in range(V):
        if not np.isfinite(bl[v]) or not use[v]:
            continue
        keep = feats
        if prune_tol > 0:
            if screen:
                var = feature_var(idx[w0:w1], val[w0:w1], ba[v], width, D)
            else:
                var = feature_var(idx, val, ba[v], width, D)
            lim = prune_tol * _np_sum(var, D)
            nk = 0
            for p in feats:
                if var[p] >= lim:
                    nk += 1
            if 0 < nk < feats.size:
                keep = np.empty(nk, np.int64)
                j = 0
                for p in feats:
                    if var[p] >= lim:
                        keep[j] = p
                        j += 1
        if keep.size < feats.size or screen:
            c2, s2 = _cols_slots(keep, blocks, width)
            l2, a2, t2, k2, cc2 = als(idx, val, mean, r, sw, ba[v:v + 1], c2, s2, P, lam_in, lam_out, probs,
                                      n_als_prune, deg, rr)
            if np.isfinite(l2[0]) and l2[0] < best:
                best = l2[0]
                o_a, o_t, o_k, o_c = a2[0].copy(), t2[0].copy(), k2[0], cc2[0].copy()
        elif bl[v] < best:
            best = bl[v]
            o_a, o_t, o_k, o_c = ba[v].copy(), bt[v].copy(), bk[v], bc[v].copy()
    return best, o_a, o_t, o_k, o_c


@njit(cache=True)
def feature_var(idx, val, a, width, n_feat):
    """Variance over rows of every feature's inner function Bc_p a_p (centering is a shift)."""
    N = idx.shape[0]
    out = np.zeros(n_feat)
    zp = np.empty(N)
    for p in range(n_feat):
        for n in range(N):
            acc = 0.0
            for s in range(p * width, (p + 1) * width):
                acc += val[n, s] * a[idx[n, s]]
            zp[n] = acc
        out[p] = _std(zp) ** 2
    return out
