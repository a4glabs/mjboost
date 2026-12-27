"""
Functional ANOVA decomposition of a fitted KAUnitBoost model

    f(x) = f0 + Σ_j f_j(x_j) + Σ_{j<k} f_jk(x_j, x_k) + r(x)

with respect to the product of the training marginals (the Hoeffding / Sobol decomposition for
independent inputs):
    f0        = E[f]
    f_j(x_j)  = E[f | x_j] − f0
    f_jk      = E[f | x_j, x_k] − f_j − f_k − f0
    r         = everything else (interactions of order 3 and higher).
f0 + Σ f_j + Σ f_jk + r equals the model's prediction at every evaluated point.

The model's structure makes this cheap:
  - the backbone (when used) is additive, so it only has main effects;
  - a unit g(Σ_p φ_p(x_p)) depends on x_j only through φ_j(x_j) and on (x_j, x_k) only through
    φ_j(x_j) + φ_k(x_k), so each of its conditional expectations is a 1-D function
        h(t) = E g(t + Σ_{p ∈ S \\ L} φ_p(X_p)),   L = {j} or {j, k},
    with the X_p independent;
  - with cv_average the prediction is the mean of the fold models; each is decomposed and averaged.

method="exact" (default): each marginal is the training column (its distinct values with their
frequencies, or n_quant equally weighted quantiles when there are more); the distribution of
Σ_{p ∈ S \\ L} φ_p(X_p) is obtained by convolving the distributions of the φ_p(X_p), linearly binned
on a common grid of n_grid steps over the range of the unit's inner sum, and h is the correlation
of g sampled on that grid with this distribution (no sampling noise; binning error O(step²)).
When nothing is left to average over (L = S) h = g is evaluated exactly, so units with at most two
features contribute nothing to r.
method="mc": the expectations are averages over a background sample W of n_bg rows whose columns
are drawn independently from the training columns, h tabulated on n_tab points (for checks: it is
exactly what fanova_blackbox computes from predictions with the same W, up to interpolation).
"""
import numpy as np
from scipy.signal import fftconvolve


def class_view(model, k):
    """The class-k logit of a multinomial KAUnitBoost as a single-output model (shallow copies): its base
    score, the class-k column of the backbone and the units of class k. The decomposition of the view is that
    of the class-k logit."""
    import copy

    def one(M):
        V = copy.copy(M)
        V.units_ = [u for u in M.units_ if getattr(u, "cls", None) == k]
        V.base_score_ = float(np.asarray(M.base_score_)[k])
        if getattr(M, "backbone_used_", None) == "fs":
            V.bb_beta_ = np.asarray(M.bb_beta_)[:, k]
        V.members_ = None
        V.loss = "logistic"           # a single log-odds-like output from here on
        return V

    ms = getattr(model, "members_", None)
    if ms:
        V = copy.copy(model)
        V.members_ = [one(M) for M in ms]
        V.units_ = [u for M in V.members_ for u in M.units_]
        V.loss = "logistic"
        return V
    return one(model)


def _members(model):
    ms = getattr(model, "members_", None)
    return list(ms) if ms else [model]


def _gfun(u):
    # the same evaluation predict() uses (KAUnitBoost._Unit.predict_from_B)
    if getattr(u, "fast", False):
        return u.g
    return lambda z: u.gbasis(z) @ u.c


def product_sample(X, n, seed):
    """n rows whose columns are drawn independently (with replacement) from the columns of X."""
    rng = np.random.default_rng(seed)
    N = len(X)
    return np.column_stack([X[rng.integers(0, N, n), p] for p in range(X.shape[1])])


def marginals(X, n_quant=2000):
    """Per column: support points and weights of its empirical distribution (distinct values and
    frequencies, or n_quant equally weighted mid-quantiles when there are more distinct values).
    NaN (a missing value, src_p8 models) is one support point carrying the missing share; a
    categorical column (codes) has few distinct values and so is its levels with their frequencies."""
    out = []
    for p in range(X.shape[1]):
        x = X[:, p]
        nan = np.isnan(x)
        if nan.any():
            obs = x[~nan]
            v, w = marginals(obs[:, None], n_quant)[0] if len(obs) else (np.zeros(0), np.zeros(0))
            out.append((np.r_[v, np.nan], np.r_[w * (1 - nan.mean()), nan.mean()]))
            continue
        u, c = np.unique(x, return_counts=True)
        if len(u) <= n_quant:
            out.append((u.astype(float), c / c.sum()))
        else:
            q = np.quantile(x, (np.arange(n_quant) + 0.5) / n_quant)
            out.append((q, np.full(n_quant, 1.0 / n_quant)))
    return out


def total_effects(model, marg, n=4096, seed=0):
    """Sobol total effect of every input: the mean squared change of the model output (log-odds; summed over the
    logits of a multinomial model) when that input alone is redrawn, halved (Jansen's estimator) — the variance
    of all terms of the functional ANOVA that contain the input, of every order. Inputs are drawn independently
    from the training marginals `marg`. Only the units that use an input are evaluated again."""
    rng = np.random.default_rng(seed)
    D, ms = len(marg), _members(model)
    A, B = (np.column_stack([v[np.searchsorted(np.cumsum(w), rng.random(n) * w.sum()).clip(0, len(v) - 1)]
                             for v, w in marg]) for _ in range(2))
    K = getattr(model, "n_classes_", 1) if getattr(model, "loss", None) == "multinomial" else 1
    delta = np.zeros((D, n, K))
    for M in ms:
        wt = 1.0 / len(ms)
        BA, BB = ([KAUDecomposition._inner(M, p, X[:, p]) for p in range(D)] for X in (A, B))
        if getattr(M, "backbone_used_", None) == "fs":
            for p in range(D):
                d = KAUDecomposition._bb_term(M, p, B[:, p]) - KAUDecomposition._bb_term(M, p, A[:, p])
                delta[p] += wt * d.reshape(n, -1)
        for u in M.units_:
            k = getattr(u, "cls", 0) if K > 1 else 0
            S = [p for p in range(D) if np.any(u.a[M.blocks_[p]:M.blocks_[p + 1]] != 0)]
            PA = {p: BA[p] @ u.a[M.blocks_[p]:M.blocks_[p + 1]] for p in S}
            g = _gfun(u) if hasattr(u, "gbasis") else (lambda z: z)
            z = sum(PA.values(), np.zeros(n))
            g0 = g(z)
            for p in S:
                zp = z - PA[p] + BB[p] @ u.a[M.blocks_[p]:M.blocks_[p + 1]]
                delta[p, :, k] += wt * M.learning_rate * (g(zp) - g0)
    return 0.5 * (delta ** 2).mean(axis=1).sum(axis=1)


def _bin(v, w, lo, step, n):
    """Linear binning of the weighted points v onto lo + step·arange(n) (keeps mass and mean)."""
    pos = np.clip((v - lo) / step, 0, n - 1 - 1e-12)
    i = np.floor(pos).astype(int)
    fr = pos - i
    pmf = np.bincount(i, w * (1 - fr), minlength=n) + np.bincount(i + 1, w * fr, minlength=n + 1)[:n]
    return pmf


def _conv(a, b):
    if len(a) == 1:
        return b * a[0]
    if len(b) == 1:
        return a * b[0]
    return fftconvolve(a, b) if min(len(a), len(b)) > 64 else np.convolve(a, b)


class KAUDecomposition:
    """Decomposition of a fitted KAUnitBoost (cv_average or single model).

    X_ref : the training inputs the model was fit on (the marginals are taken from its columns)
    """

    def __init__(self, model, X_ref, method="exact", n_grid=2048, n_quant=2000,
                 n_bg=1000, n_tab=257, seed=0, n_dense=1025, marg=None):
        # marg: the output of marginals(X_ref, n_quant), precomputed (X_ref is then not used)
        self.D = len(marg) if marg is not None else X_ref.shape[1]
        self.method = method
        self.n_grid, self.n_tab = n_grid, n_tab
        if method == "mc":
            self.W = product_sample(X_ref, n_bg, seed)
            self.marg = [(self.W[:, p], np.full(n_bg, 1.0 / n_bg)) for p in range(self.D)]
        elif method == "exact":
            self.W = None
            self.marg = marg if marg is not None else marginals(X_ref, n_quant)
        else:
            raise ValueError(method)
        self.members = _members(model)
        wK = 1.0 / len(self.members)
        self.f0 = 0.0
        self.bb = []          # (member index, feature, weight, centering constant)
        self.units = []       # per-unit records
        self.pairs = set()
        for mi, M in enumerate(self.members):
            self.f0 += wK * M.base_score_
            if getattr(M, "backbone_used_", None) == "fs":
                for p in range(self.D):
                    v, w = self.marg[p]
                    c = float(w @ self._bb_term(M, p, v))
                    self.bb.append((mi, p, wK, c))
                    self.f0 += wK * c
            BM = [self._inner(M, p, self.marg[p][0]) for p in range(self.D)]
            dense = {}
            for u in M.units_:
                w = wK * M.learning_rate
                blocks = [u.a[M.blocks_[p]:M.blocks_[p + 1]] for p in range(self.D)]
                S = [p for p in range(self.D) if np.any(blocks[p] != 0)]
                PhiM = {p: BM[p] @ blocks[p] for p in S}          # φ_p on the support of X_p
                if not S:
                    # no inner feature: a constant
                    self.f0 += w * (float(_gfun(u)(np.zeros(1))[0]) if hasattr(u, "gbasis") else 0.0)
                    continue
                if not hasattr(u, "gbasis"):
                    # additive-stage learner: g = identity, main effects only
                    cs = {p: float(self.marg[p][1] @ PhiM[p]) for p in S}
                    self.units.append(dict(mi=mi, w=w, S=S, a={p: blocks[p] for p in S}, add=True, c=cs))
                    self.f0 += w * sum(cs.values())
                    continue
                g = _gfun(u)
                # range of each φ_p over its whole (clamped) input range
                rng_ = {}
                for p in S:
                    if p not in dense:
                        b = M.bases_[p]
                        if hasattr(b, "levels"):            # categorical (src_p8): its levels
                            xs = b.levels.astype(float)
                        else:
                            xs = np.unique(np.r_[np.linspace(b.lo, b.hi, n_dense), b.interior])
                            if getattr(b, "miss", False):   # the value at NaN (src_p8)
                                xs = np.r_[xs, np.nan]
                        dense[p] = self._inner(M, p, xs)
                    v = dense[p] @ blocks[p]
                    rng_[p] = (min(v.min(), PhiM[p].min()), max(v.max(), PhiM[p].max()))
                if method == "mc":
                    f0u, tab_main, tab_pair = self._unit_mc(g, S, PhiM, rng_)
                else:
                    f0u, tab_main, tab_pair = self._unit_exact(g, S, PhiM, rng_)
                self.pairs.update(tab_pair)
                self.units.append(dict(mi=mi, w=w, S=S, a={p: blocks[p] for p in S}, add=False, g=g, f0u=f0u,
                                       main=tab_main, pair=tab_pair))
                self.f0 += w * f0u
        self.pairs = sorted(self.pairs)

    # ── conditional expectations of one unit ──
    def _unit_mc(self, g, S, PhiW, rng_):
        nb = len(self.W)
        f0u = float(g(sum(PhiW[p] for p in S)).mean())
        rest = lambda drop: sum((PhiW[p] for p in S if p not in drop), np.zeros(nb))

        def tab(off, lo, hi):
            t = np.linspace(lo, hi, self.n_tab)
            return t, g((t[:, None] + off[None, :]).ravel()).reshape(self.n_tab, -1).mean(axis=1)
        tm = {j: (tab(rest((j,)), *rng_[j]) if len(S) > 1 else None) for j in S}
        tp = {}
        for i, j in enumerate(S):
            for k in S[i + 1:]:
                tp[(j, k)] = (tab(rest((j, k)), rng_[j][0] + rng_[k][0], rng_[j][1] + rng_[k][1])
                              if len(S) > 2 else None)
        return f0u, tm, tp

    def _unit_exact(self, g, S, PhiM, rng_):
        s = len(S)
        if s == 1:
            j = S[0]
            return float(self.marg[j][1] @ g(PhiM[j])), {j: None}, {}
        lo = np.array([rng_[p][0] for p in S])
        hi = np.array([rng_[p][1] for p in S])
        span = float((hi - lo).sum())
        step = span / self.n_grid if span > 0 else 1.0
        npts = np.maximum(np.ceil((hi - lo) / step).astype(int) + 1, 2)
        pmf = [_bin(PhiM[p], self.marg[p][1], lo[i], step, npts[i]) for i, p in enumerate(S)]
        n_full = int((npts - 1).sum()) + 1
        Gf = g(lo.sum() + step * np.arange(n_full))         # g on the grid of the full inner sum
        pre = [np.ones(1)]
        for i in range(s):
            pre.append(_conv(pre[-1], pmf[i]))
        suf = [np.ones(1)] * (s + 1)
        for i in range(s - 1, -1, -1):
            suf[i] = _conv(pmf[i], suf[i + 1])
        f0u = float(pre[s] @ Gf[:len(pre[s])])

        def h(L_idx, pmf_rest):
            # h(t) on t = Σ_{L} lo + step·i, i < n_t, from g on the full grid and the distribution
            # of the remaining sum (which starts at Σ_{rest} lo on the same grid)
            n_t = int((npts[L_idx] - 1).sum()) + 1
            G = Gf[:n_t + len(pmf_rest) - 1]
            vals = fftconvolve(G, pmf_rest[::-1], mode="valid") if len(pmf_rest) > 64 else \
                np.correlate(G, pmf_rest, mode="valid")
            return lo[L_idx].sum() + step * np.arange(n_t), vals

        tm = {S[i]: h([i], _conv(pre[i], suf[i + 1])) for i in range(s)}
        tp = {}
        for a in range(s):
            mid = np.ones(1)
            for b in range(a + 1, s):
                if s == 2:
                    tp[(S[a], S[b])] = None
                else:
                    tp[(S[a], S[b])] = h([a, b], _conv(_conv(pre[a], mid), suf[b + 1]))
                mid = _conv(mid, pmf[b])
        return f0u, tm, tp

    # ── pieces of the model ──────────────────
    @staticmethod
    def _inner(M, p, x):
        return M.bases_[p](x) - M.col_means_[p]

    @staticmethod
    def _bb_term(M, p, x):
        bb = M.bb_
        s, e = bb.blocks[p], bb.blocks[p + 1]
        return (bb.bases[p](x) - bb.means[p]) @ M.bb_beta_[s:e]

    @staticmethod
    def _h(tab, g, t):
        return g(t) if tab is None else np.interp(t, tab[0], tab[1])

    # ── evaluation ───────────────────────────
    def components(self, X):
        """f0, main (n × D), pair {(j, k): n}, rest (n) and their sum `pred` at the rows of X."""
        n = len(X)
        main = np.zeros((n, self.D))
        pair = {pk: np.zeros(n) for pk in self.pairs}
        rest = np.zeros(n)
        for mi, p, w, c in self.bb:
            main[:, p] += w * (self._bb_term(self.members[mi], p, X[:, p]) - c)
        cache = {}
        for U in self.units:
            M = self.members[U["mi"]]
            Phi = {}
            for p in U["S"]:
                key = (U["mi"], p)
                if key not in cache:
                    cache[key] = self._inner(M, p, X[:, p])
                Phi[p] = cache[key] @ U["a"][p]
            w = U["w"]
            if U["add"]:
                for p in U["S"]:
                    main[:, p] += w * (Phi[p] - U["c"][p])
                continue
            g, f0u = U["g"], U["f0u"]
            full = g(sum(Phi[p] for p in U["S"]))
            m = {j: self._h(U["main"][j], g, Phi[j]) - f0u for j in U["S"]}
            acc = full - f0u
            for j in U["S"]:
                main[:, j] += w * m[j]
                acc -= m[j]
            for (j, k), tab in U["pair"].items():
                v = self._h(tab, g, Phi[j] + Phi[k]) - m[j] - m[k] - f0u
                pair[(j, k)] += w * v
                acc -= v
            rest += w * acc
        pred = self.f0 + main.sum(axis=1) + sum(pair.values(), np.zeros(n)) + rest
        return dict(f0=self.f0, main=main, pair=pair, rest=rest, pred=pred)

    def main_curve(self, p, x):
        """f_p at the values x of feature p."""
        out = np.zeros(len(x))
        for mi, q, w, c in self.bb:
            if q == p:
                out += w * (self._bb_term(self.members[mi], p, x) - c)
        for U in self.units:
            if p not in U["S"]:
                continue
            phi = self._inner(self.members[U["mi"]], p, x) @ U["a"][p]
            if U["add"]:
                out += U["w"] * (phi - U["c"][p])
            else:
                out += U["w"] * (self._h(U["main"][p], U["g"], phi) - U["f0u"])
        return out

    def pair_surface(self, j, k, xj, xk):
        """f_jk on the grid xj × xk (j < k)."""
        out = np.zeros((len(xj), len(xk)))
        for U in self.units:
            if U["add"] or (j, k) not in U["pair"]:
                continue
            M = self.members[U["mi"]]
            pj = self._inner(M, j, xj) @ U["a"][j]
            pk = self._inner(M, k, xk) @ U["a"][k]
            g, f0u = U["g"], U["f0u"]
            mj = self._h(U["main"][j], g, pj) - f0u
            mk = self._h(U["main"][k], g, pk) - f0u
            T = pj[:, None] + pk[None, :]
            h = self._h(U["pair"][(j, k)], g, T.ravel()).reshape(T.shape)
            out += U["w"] * (h - mj[:, None] - mk[None, :] - f0u)
        return out

    def centering(self):
        """max over features of |E f_j| under the marginal used (0 up to binning / sampling)."""
        return max(abs(float(w @ self.main_curve(p, v))) for p, (v, w) in enumerate(self.marg))

    def support_sizes(self):
        return np.array([len(U["S"]) for U in self.units])


def fanova_blackbox(f, W, X, pairs, chunk=400_000):
    """The same decomposition from predictions of f (callable on (n, D) arrays) alone, with the
    expectations taken over the rows of W: f_j(x) = mean_w f(x_j, W_{w,-j}) − f0, f_jk likewise."""
    n, D = X.shape
    nb = len(W)

    def cond(cols):
        out = np.empty(n)
        step = max(1, chunk // nb)
        for s in range(0, n, step):
            e = min(n, s + step)
            R = np.repeat(W[None], e - s, axis=0)
            for c in cols:
                R[:, :, c] = X[s:e, c][:, None]
            out[s:e] = f(R.reshape(-1, D)).reshape(e - s, nb).mean(axis=1)
        return out

    f0 = float(f(W).mean())
    main = np.column_stack([cond((j,)) - f0 for j in range(D)])
    pair = {(j, k): cond((j, k)) - main[:, j] - main[:, k] - f0 for j, k in pairs}
    pred = f(X)
    rest = pred - f0 - main.sum(axis=1) - sum(pair.values(), np.zeros(n))
    return dict(f0=f0, main=main, pair=pair, rest=rest, pred=pred)


def summarize(C, y=None):
    """Variance shares of the parts at the evaluated rows and (with y) the RMSE of the
    truncated models f0 + Σ f_j and f0 + Σ f_j + Σ f_jk."""
    f = C["pred"]
    m = C["main"].sum(axis=1)
    pp = sum(C["pair"].values(), np.zeros(len(f)))
    r = C["rest"]
    v = f.var()
    out = dict(var_main=m.var() / v, var_pair=pp.var() / v, var_rest=r.var() / v,
               r2_main=1 - (pp + r).var() / v, r2_upto2=1 - r.var() / v)
    if y is not None:
        rm = lambda p: float(np.sqrt(np.mean((y - p) ** 2)))
        out.update(rmse_full=rm(f), rmse_main=rm(C["f0"] + m), rmse_upto2=rm(C["f0"] + m + pp))
    return out
