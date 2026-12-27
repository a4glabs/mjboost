"""
KAUnitBoost — gradient boosting whose weak learner is one Kolmogorov–Arnold unit

    h_m(x) = g_m( Σ_p φ_{m,p}(x_p) ),

inner φ_{m,p} and outer g_m are penalized cubic B-splines (P-splines).
Each unit is fit to the residual in closed form by alternating least squares:
  g-step : 1D P-spline regression of r on z = Σ_p φ_p(x_p)
  φ-step : Gauss–Newton — linearize g around z, solve one weighted additive
           P-spline regression for all inner coefficients jointly
No gradient descent. After M rounds the model is a [D, M, 1] KAN grown one
hidden unit at a time.

Unit initializations (best training loss kept):
  - additive fit of r (first-order structure, g ≈ identity)
  - principal Hessian directions of r (Li 1992): eigenvectors of
    E[r (x-x̄)(x-x̄)ᵀ] — the directions along which a quadratic g exposes
    pairwise interactions (e.g. x1·x2 = ((x1+x2)² - (x1-x2)²)/4)

Optional (all off by default, so the defaults reproduce the first version):
  fs_unit   : every penalized solve inside a unit (φ-step, g-step, additive init)
              chooses its own smoothing parameters — one per inner feature and one
              for g — by the generalized Fellner–Schall update (Wood & Fasiolo 2017)
  backbone  : 'fs' fits a full additive P-spline model with per-feature smoothing
              (same update) before the units; 'auto' fits with and without it and
              keeps the one with the lower inner-validation loss
  refit     : after early stopping picks the number of units, refit on all data
  sparse_gram : B-spline sparsity in the unit fits, compiled ALS (_kernels: C++, or numba)

Categorical and missing inputs (src_p8; without them every computation is that of src_p7):
  cat_features : columns holding category codes. Such a column is one input: its inner function
                 φ_p is a table with one value per training level (one-hot basis; NaN is a level
                 of its own). In the
                 units the level values are shrunk like an m-estimate — a ridge worth cat_prior
                 rows of average weight (scale-free) — and in the backbone by a ridge whose weight
                 Fellner–Schall estimates (a random effect). The principal-Hessian-direction
                 initializations see the column through the shrunk level means of the current
                 residual, standardized.
  NaN in a numeric column: its inner function gets one extra coefficient, the value φ_p(NaN),
                 next to the spline of the observed values (unpenalized, as the missing indicator
                 it replaces); pHd sees the training median.
  A level not seen in training, and NaN in a numeric column without NaN in training, get an
  all-zero basis row (raw value 0: the unweighted mean of the coefficients, which the penalties
  make the reference point).

Binary classification (src_p9; loss='logistic'; with loss='squared' every computation is that of src_p8):
  F is the log-odds. Each round takes a Newton step (LogitBoost-style): with p = sigmoid(F), the
  unit is fitted by weighted least squares to the working response (y - p)/h, clipped to |.| <= z_max,
  with row weights h = p(1 - p) (the g-step, the phi-step and the additive initialization are
  weighted; the principal Hessian directions use the gradient y - p). The base score is the log-odds
  of the training mean, the backbone is a logistic additive P-spline model fitted by penalized IRLS
  (Fellner-Schall smoothing in every iteration, at most bb_irls iterations), and early stopping and
  the inner cross-validation use the validation log-loss.

Multiclass classification (mjboost 0.2.0; loss='multinomial', labels 0..K-1, K >= 3; the other losses are
untouched): F is a vector of K logits and the probabilities are its softmax. Each round takes one Newton step per
class with the diagonal of the softmax Hessian scaled by K/(K-1) (as in LightGBM): with p the softmax of F at the
start of the round, class k gets one unit fitted by weighted least squares to (y_k - p_k)/h_k, clipped to
|.| <= z_max, with row weights h_k = K/(K-1) p_k (1 - p_k). A round adds K units, one per class. The base score is
the centred log of the class priors, the backbone is one additive P-spline predictor per class fitted by the same
diagonal-Newton IRLS, and early stopping and the inner cross-validation use the multinomial log-loss.

Row weights, given validation rows, shared fits (mjboost 0.3.0; without them every computation is that of 0.2.0):
  fit(sample_weight=w) : w is scaled to mean 1 over the training rows of every fit and multiplies the squared error
                 (or the Newton weights) in the base score, the backbone, the unit fits and the principal Hessian
                 directions, and the validation loss. Knots and column centering do not use it.
  fit(splits=[(train rows, validation rows), ...]) replaces the random inner folds.
  fit(memo=...) : a store of inner-CV fits shared by several fit calls on the same data and settings that differ
                 only in cv_grid (the two races); a fit found there is not repeated.
"""

import copy
import time
import numpy as np
from typing import List, Optional
from scipy.linalg import cho_factor, cho_solve, lapack
from scipy.interpolate import BSpline
from . import _kernels as _kn       # compiled kernels of the sparse_gram path (C++, or numba)


def _sigmoid(F: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * F))


def _logloss_rows(y: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Per-row log-loss of labels y in {0, 1} at log-odds F."""
    return np.logaddexp(0.0, F) - y * F


def _softmax(F: np.ndarray) -> np.ndarray:
    Z = np.exp(F - F.max(axis=1, keepdims=True))
    return Z / Z.sum(axis=1, keepdims=True)


def _mlogloss_rows(y: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Per-row multinomial log-loss of class codes y at logits F (n, K)."""
    m = F.max(axis=1)
    return m + np.log(np.exp(F - m[:, None]).sum(axis=1)) - F[np.arange(len(y)), y.astype(np.int64)]


def _diff_penalty(k: int, order: int = 2) -> np.ndarray:
    if k <= order:
        return np.eye(k)
    Dm = np.diff(np.eye(k), n=order, axis=0)
    return Dm.T @ Dm


def _quantile_interior(x: np.ndarray, n_knots: int) -> np.ndarray:
    interior = np.unique(np.quantile(x, np.linspace(0, 1, n_knots + 2)))
    if len(interior) < 2:
        interior = np.array([x.min() - 0.5, x.max() + 0.5])
    return interior.astype(float)


def _solve_pd(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    try:
        return cho_solve(cho_factor(A), b)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, b, rcond=None)[0]


def _inv_pd(A: np.ndarray, jitter: float) -> np.ndarray:
    for j in (0.0, jitter, 1e3 * jitter):
        try:
            return cho_solve(cho_factor(A + j * np.eye(len(A))), np.eye(len(A)))
        except np.linalg.LinAlgError:
            pass
    return np.linalg.pinv(A)


def _inv_pd_fast(A: np.ndarray, jitter: float) -> np.ndarray:
    """_inv_pd from the Cholesky factor (LAPACK potrf + potri, ~K³ instead of ~2.3 K³ flops)."""
    for j in (0.0, jitter, 1e3 * jitter):
        U, info = lapack.dpotrf(A + j * np.eye(len(A)), lower=False, clean=True)
        if info == 0:
            Ai, info = lapack.dpotri(U, lower=False)
            if info == 0:
                return np.triu(Ai) + np.triu(Ai, 1).T
    return np.linalg.pinv(A)


def _fs_solve(G, rhs, yy, N, blocks, S_list, lam, n_iter=10, tol=1e-3, beta_tol=0.0, fast_inv=False,
              fit_tol=0.0, ranks=None):
    """
    Penalized least squares  min ||y - Xβ||² + Σ_j λ_j β_jᵀ S_j β_j  from the Gram
    quantities G = XᵀX, rhs = Xᵀy, yy = yᵀy, with the smoothing parameters updated by
    the generalized Fellner–Schall iteration (Wood & Fasiolo 2017, Gaussian case):
        λ_j ← φ̂ (rank S_j − λ_j tr(A⁻¹ S_j)) / β_jᵀ S_j β_j,   A = G + Σ λ_j S_j.
    `blocks` are the column offsets of the penalty blocks; λ is warm-started from `lam`.
    Stops when every log λ_j moves less than `tol`, or (beta_tol > 0) when the relative
    change of β falls below beta_tol (λ of irrelevant terms can creep towards the bound
    for many iterations without changing the fit), or (fit_tol > 0) when the fitted values
    change by less than fit_tol relative to their norm, ||X(β − β_prev)|| ≤ fit_tol ||Xβ||.
    """
    K = G.shape[0]
    scale = max(np.trace(G) / K, 1e-12)
    ridge = 1e-8 * scale * np.eye(K)
    # rank of each penalty: second differences unless given (categorical ridge, missing value)
    ranks = np.array([max(S.shape[0] - 2, 1) for S in S_list] if ranks is None else ranks, float)
    lo, hi = 1e-7 * scale, 1e9 * scale
    lam = np.clip(np.asarray(lam, float).copy(), lo, hi)
    beta_prev = None
    for _ in range(max(n_iter, 1)):
        A = G + ridge
        for j, S in enumerate(S_list):
            s, e = blocks[j], blocks[j + 1]
            A[s:e, s:e] += lam[j] * S
        Ainv = (_inv_pd_fast if fast_inv else _inv_pd)(A, 1e-6 * scale)
        beta = Ainv @ rhs
        if n_iter == 0:
            break
        if beta_tol > 0 and beta_prev is not None and \
                np.linalg.norm(beta - beta_prev) <= beta_tol * max(np.linalg.norm(beta), 1e-300):
            break
        if fit_tol > 0 and beta_prev is not None:
            d = beta - beta_prev
            if float(d @ G @ d) <= fit_tol ** 2 * max(float(beta @ G @ beta), 1e-300):
                break
        beta_prev = beta
        rss = max(yy - 2 * beta @ rhs + beta @ G @ beta, 1e-12 * max(yy, 1e-12))
        tau = float(np.sum(Ainv * G))
        phi = rss / max(N - tau, 1.0)
        new = lam.copy()
        for j, S in enumerate(S_list):
            s, e = blocks[j], blocks[j + 1]
            bSb = float(beta[s:e] @ S @ beta[s:e])
            tr = lam[j] * float(np.sum(Ainv[s:e, s:e] * S))
            new[j] = phi * max(ranks[j] - tr, 1e-3) / max(bSb, 1e-300)
        new = np.clip(new, lo, hi)
        done = np.max(np.abs(np.log(new) - np.log(lam))) < tol
        lam = new
        if done:
            break
    return beta, lam


class _Basis1D:
    """Clamped cubic B-spline basis on quantile knots; constant extrapolation.
    discrete=True puts a knot at every distinct value when there are few of them.
    (The first version evaluated the basis with kanboost_fast._bspline_basis, which
    returns an all-zero row at x = hi, i.e. at the training maximum and for every
    clipped point beyond it; scipy's design matrix is exact there.)"""

    def __init__(self, x: np.ndarray, n_knots: int, degree: int = 3, discrete: bool = False):
        self.degree = degree
        obs = ~np.isnan(x)
        self.miss = not obs.all()       # NaN in training: one more coefficient, the value φ(NaN)
        if self.miss:
            x = x[obs] if obs.any() else np.zeros(1)
        u = np.unique(x) if discrete else None
        if discrete and 2 <= len(u) <= n_knots + 2:
            self.interior = u.astype(float)
        else:
            self.interior = _quantile_interior(x, n_knots)
        self.lo, self.hi = float(self.interior[0]), float(self.interior[-1])
        self.k_s = len(self.interior) + degree - 1      # spline functions
        self.k = self.k_s + int(self.miss)              # columns (spline, then the NaN column)
        self.t = np.r_[[self.lo] * degree, self.interior, [self.hi] * degree]

    @classmethod
    def from_knots(cls, t: np.ndarray, degree: int = 3) -> "_Basis1D":
        """Basis on a clamped knot vector t = [lo]*degree + interior + [hi]*degree."""
        b = cls.__new__(cls)
        b.degree, b.t = degree, np.asarray(t, float)
        b.interior = b.t[degree:len(b.t) - degree]
        b.lo, b.hi = float(b.interior[0]), float(b.interior[-1])
        b.k = b.k_s = len(b.interior) + degree - 1
        b.miss = False
        return b

    @property
    def S(self) -> np.ndarray:
        """Penalty: second differences of the spline coefficients; the NaN value is free."""
        S = _diff_penalty(self.k_s)
        if self.miss:
            S = np.pad(S, ((0, 1), (0, 1)))
        return S

    @property
    def rank(self) -> int:
        return max(self.k_s - 2, 1)

    # x is clipped to [lo, hi] = [t_k, t_n] first, so extrapolate=True only skips scipy's
    # bounds check (a Python-level min/max over x); the matrix is identical
    def __call__(self, x: np.ndarray) -> np.ndarray:
        nan = np.isnan(x)
        if not self.miss and not nan.any():
            xc = np.clip(x, self.lo, self.hi)
            return BSpline.design_matrix(xc, self.t, self.degree, extrapolate=True).toarray()
        B = np.zeros((len(x), self.k))
        ok = ~nan
        if ok.any():
            B[ok, :self.k_s] = BSpline.design_matrix(np.clip(x[ok], self.lo, self.hi), self.t, self.degree,
                                                     extrapolate=True).toarray()
        if self.miss:
            B[nan, self.k_s] = 1.0
        return B

    def rows(self, x: np.ndarray):
        """The degree + 1 nonzero basis positions and values of every row of __call__(x); a NaN
        row has its one nonzero (the NaN column) in the first slot and zeros in the others."""
        nan = np.isnan(x)
        d1 = self.degree + 1
        if nan.any():
            idx, val = np.zeros((len(x), d1), np.int64), np.zeros((len(x), d1))
            ok = ~nan
            if ok.any():
                idx[ok], val[ok] = self.rows(x[ok])
            if self.miss:
                idx[nan] = self.k_s
                val[nan, 0] = 1.0
            return idx, val
        dm = BSpline.design_matrix(np.clip(x, self.lo, self.hi), self.t, self.degree, extrapolate=True)
        assert dm.nnz == d1 * len(x)
        return dm.indices.reshape(-1, d1), dm.data.reshape(-1, d1)

    def rows_d(self, x: np.ndarray):
        """First nonzero position, values and first derivatives of the degree + 1 nonzero
        basis functions at every x (derivatives are zero outside [lo, hi])."""
        return _kn.bspl_rows(np.ascontiguousarray(x, dtype=float), self.t, self.degree, self.k)

    def spline(self, x: np.ndarray, c: np.ndarray) -> np.ndarray:
        """__call__(x) @ c from the nonzeros."""
        i0, B, _ = self.rows_d(x)
        return _kn.rows_apply(i0, B, c)

    def deriv_c(self, x: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Derivative of the spline with coefficients c (zero outside [lo, hi])."""
        d = BSpline(self.t, c, self.degree).derivative()(np.clip(x, self.lo, self.hi))
        d[(x < self.lo) | (x > self.hi)] = 0.0
        return d


def _cat_codes(x: np.ndarray) -> np.ndarray:
    """Category codes of a column, NaN as the level -1."""
    return np.where(np.isnan(x), -1.0, x)


class _CatBasis:
    """One-hot basis of a categorical column: one coefficient per training level (NaN counts
    as the level -1); a level not seen in training gives an all-zero row. Penalty: identity
    (the backbone's Fellner–Schall weight makes it a random effect; units use the scale-free
    m-estimate ridge of KAUnitBoost.cat_prior instead). rows() keeps degree + 1 slots like the
    spline bases: the level in the first slot, zeros in the others."""

    degree = 3

    def __init__(self, x: np.ndarray):
        self.levels = np.unique(_cat_codes(x))
        self.k = self.k_s = len(self.levels)
        self.miss = False

    def position(self, x: np.ndarray):
        """Column of every value and whether its level was seen in training."""
        c = _cat_codes(x)
        pos = np.clip(np.searchsorted(self.levels, c), 0, self.k - 1)
        return pos, self.levels[pos] == c

    @property
    def S(self) -> np.ndarray:
        return np.eye(self.k)

    @property
    def rank(self) -> int:
        return self.k

    def __call__(self, x: np.ndarray) -> np.ndarray:
        pos, seen = self.position(x)
        B = np.zeros((len(x), self.k))
        B[np.flatnonzero(seen), pos[seen]] = 1.0
        return B

    def rows(self, x: np.ndarray):
        pos, seen = self.position(x)
        idx = np.repeat(pos[:, None].astype(np.int64), self.degree + 1, axis=1)
        val = np.zeros((len(x), self.degree + 1))
        val[:, 0] = seen
        return idx, val


class _Unit:
    def __init__(self, a: np.ndarray, gbasis: _Basis1D, c: np.ndarray, fast: bool = False):
        self.a = a              # inner coefficients (stacked over features)
        self.gbasis = gbasis    # outer basis on z
        self.c = c              # outer coefficients
        self.fast = fast        # evaluate g from the nonzeros of its design (compiled)

    def g(self, z: np.ndarray) -> np.ndarray:
        """Outer function at inner projections z (compiled; fast units)."""
        return _kn.spline_eval(z, self.gbasis.t, self.gbasis.k, self.c)

    def predict_from_B(self, Bc: np.ndarray) -> np.ndarray:
        if getattr(self, "fast", False):
            return self.g(Bc @ self.a)
        return self.gbasis(Bc @ self.a) @ self.c


class _AddUnit:
    """Additive-stage learner: joint additive P-spline fit, outer g = identity."""

    def __init__(self, a: np.ndarray):
        self.a = a

    def predict_from_B(self, Bc: np.ndarray) -> np.ndarray:
        return Bc @ self.a


class _Additive:
    """Centered additive P-spline design over all features (used by units and backbone)."""

    def __init__(self, X: np.ndarray, n_knots: int, discrete: bool, cat=()):
        self.bases = [_CatBasis(X[:, p]) if p in cat else _Basis1D(X[:, p], n_knots, discrete=discrete)
                      for p in range(X.shape[1])]
        self.means = [b(X[:, p]).mean(axis=0) for p, b in enumerate(self.bases)]
        self.blocks = np.cumsum([0] + [b.k for b in self.bases])
        self.S = [b.S for b in self.bases]
        self.ranks = [b.rank for b in self.bases]

    def design(self, X: np.ndarray) -> np.ndarray:
        return np.hstack([b(X[:, p]) - self.means[p] for p, b in enumerate(self.bases)])


def _threaded(n_threads, f, args):
    """f(*args) with n_threads threads per unit fit (C++ kernels; the result does not depend on it)."""
    before, _kn.threads = _kn.threads, max(1, int(n_threads))
    try:
        return f(*args)
    finally:
        _kn.threads = before


def _cv_backbone(model, X, y, tr, va):
    """Backbone of one inner fold (shared by all candidates that use it)."""
    from threadpoolctl import threadpool_limits
    m = copy.copy(model)
    t0 = time.process_time()
    w_tr, w_va = model._row_w(tr), model._row_w(va)
    if model._logistic() or model._multi():
        base = model._base(y[tr], w_tr)
        with threadpool_limits(1):
            out = m._select_backbone(X[tr], y[tr], X[va], y[va], model.n_knots_bb, base=base, w=w_tr, wv=w_va)
        out["cpu"] = time.process_time() - t0
        return out
    base = model._base(y[tr], w_tr)
    with threadpool_limits(1):
        out = m._select_backbone(X[tr], y[tr] - base, X[va], y[va] - base, model.n_knots_bb, w=w_tr, wv=w_va)
    out["cpu"] = time.process_time() - t0
    return out


def _cv_member(model, X, y, tr, va, cand, verbose=False, bb_pre=None, stop_at=None, prev=None):
    """One inner-CV fit of a copy of `model` with backbone option and resolution `cand`.
    stop_at pauses the boosting after that many rounds; prev (a paused member) resumes it."""
    from threadpoolctl import threadpool_limits
    m = copy.copy(model)
    for k, v in cand[1]:
        setattr(m, k, v)
    m._bb_knots_fixed, m._bb_scores_, m.members_ = None, {}, None
    m._bb_pre = bb_pre if cand[0] == "fs" else None
    t0 = time.process_time()
    with threadpool_limits(1):      # single-threaded BLAS: the fit path is thread-count sensitive
        m._fit_core(X, y, tr, va, cand[0], model.n_rounds, 0, verbose, stop_at=stop_at,
                    state=None if prev is None else prev._state)
    m._cpu = time.process_time() - t0 + (0.0 if prev is None else prev._cpu)
    m._sp_idx = m._sp_val = m._sw = m._w = None        # training-row arrays: not needed after the fit
    return m


class KAUnitBoost:
    """
    Parameters
    ----------
    n_rounds      : maximum number of KA units
    learning_rate : shrinkage ν
    n_knots_in    : interior knots for inner φ (per feature, quantile placed)
    n_knots_out   : interior knots for outer g (quantile placed on z)
    lam_in        : 2nd-difference penalty on inner coefficients (per-sample scale;
                    with fs_unit it is only the starting value)
    lam_out       : 2nd-difference penalty on outer coefficients (per-sample scale)
    n_als         : alternating g-step / φ-step iterations per unit
    n_als_prune   : the same for the refit after support pruning (None = n_als)
    n_hess        : number of principal-Hessian-direction initializations
    prune_tol     : drop inner features carrying < prune_tol of the unit's inner
                    variance and refit (0 disables)
    additive_stage: first boost joint additive P-spline fits (g = identity) until
                    the validation loss stalls, then switch to KA units
    n_rounds_add  : maximum number of additive-stage rounds
    val_frac      : held-out fraction of the training data for early stopping
    patience      : early-stopping patience (rounds)
    discrete_knots: knot at every distinct value of low-cardinality features
    fs_unit       : per-feature (and outer) smoothing parameters inside each unit by
                    Fellner–Schall updates instead of the fixed lam_in / lam_out
    backbone      : None, 'fs' (additive P-spline model with Fellner–Schall smoothing
                    fitted first) or 'auto' (pick with/without by validation loss)
    n_knots_bb    : interior knots of the backbone splines, or 'auto' (chosen from
                    KNOTS_BB_GRID by the held-out loss of the backbone alone)
    refit         : refit on all data with the early-stopped number of units
    cv_folds      : > 1 replaces the single held-out split by inner K-fold CV for these
                    choices (number of units, backbone, its resolution), then refits on all
                    data (no additive stage in this mode)
    subsample     : fraction of training rows drawn (without replacement) for each unit
    colsample     : fraction of features a unit may use, drawn per unit
    m_max         : cap on the features a unit may use: round(colsample × min(D, m_max)) features
                    are drawn per unit (None = no cap). With D <= m_max nothing changes (the same
                    draws as without the cap), so the fit is identical to m_max = None
    cv_average    : with cv_folds, predict with the average of the K fold models (each
                    early-stopped on its own held-out fold) instead of refitting one model
    res_grid      : with cv_folds, candidate (n_knots_in, n_knots_out) pairs chosen by the CV
    cv_grid       : with cv_folds, list of parameter overrides (dicts) chosen by the CV,
                    crossed with the backbone options; supersedes res_grid
    cv_halving    : successive halving over the inner folds — after each fold only the
                    better half of the CV candidates (by mean best validation loss so far)
                    continues
    cv_race       : > 0 runs all candidates on the first inner fold only, keeps this many
                    finalists and runs them on the remaining folds; the final choice is made
                    on all folds among the finalists
    init_screen   : > 0 runs each unit initialization for this many ALS iterations and
                    finishes (n_als iterations + support pruning) only the best one
    prune_all_inits : False prunes and refits only the best initialization (5 instead of 8
                    ALS fits per unit)
    bb_tol, bb_beta_tol : Fellner–Schall stopping rule of the backbone (log λ change;
                    relative coefficient change, 0 = off)
    bb_fit_tol    : the backbone's Fellner–Schall iteration also stops when the fitted values
                    change by less than this fraction of their norm (0 = off): λ of a term that
                    is being smoothed to a line keeps moving towards its bound long after the
                    fit has settled
    bb_warm       : with n_knots_bb='auto', start the Fellner–Schall iterations of each
                    backbone resolution from the smoothing parameters of the previous (coarser)
                    one, scaled by (basis size ratio)³ — the second-difference penalty of a
                    fixed function grows as h⁻³ — instead of from N·1e-3
    inits_per_unit: number of initializations tried per unit. None = all (additive + n_hess
                    principal Hessian directions); k >= 2 = additive + (k - 1) of the pHd
                    directions, taken in rotation over the rounds; 1 = one of all of them in
                    rotation
    refit_top     : only the refit_top initializations with the lowest loss after the first ALS
                    go on to support pruning and the refit (None = all). sparse_gram only
    rank_pruned   : refit_top then acts only when a row window is used (screen_frac): every
                    initialization is pruned first, then scored on all rows by one outer fit with
                    its window-fitted inner functions; only the refit_top best of those are refit
                    on all rows (the others stay in the comparison as scored). Without a window
                    all initializations are pruned and refit. sparse_gram only
    screen_frac, screen_min : the first ALS of a unit (every initialization on all its features,
                    before support pruning) runs on a window of max(screen_min, screen_frac × N)
                    training rows, re-drawn for every unit; the refit after pruning uses all rows
                    (also when nothing was pruned). No effect when the window covers all rows.
                    sparse_gram only
    cv_rungs      : with cv_race, [(round, z), ...]: the first-fold fits are paused at these
                    rounds and a candidate is stopped (and leaves the race) when its squared
                    validation errors, at its best round so far, exceed the leader's by more than
                    z standard errors of the paired difference over the validation rows
    cv_race_z     : with cv_race, a finalist also has to pass a paired test on the validation
                    rows of the first fold: it is dropped when its squared errors exceed the
                    leader's by more than cv_race_z standard errors of the paired difference
                    (so large data sets carry fewer finalists to the remaining folds)
    patience_min  : early-stopping patience min(patience, patience_min + best number of
                    units so far) — short while the model is small
    bb_share_knots: with cv_folds and n_knots_bb='auto', choose the backbone resolution on the
                    first inner fold only and reuse it on the other folds (fitted when a
                    backbone candidate reaches them)
    bb_basis_cap, bb_basis_max : backbone resolutions whose total basis size exceeds
                    bb_basis_cap × (training rows) or bb_basis_max are not tried
    fast_bb       : backbone Fellner–Schall iterations invert A from its Cholesky factor
                    (LAPACK potri) instead of solving against the identity — same matrix,
                    rounded differently, ~2.3× fewer flops
    sparse_gram   : use the B-spline sparsity (degree + 1 nonzeros per feature and row):
                    φ-step normal equations JᵀJ, Jᵀt and the inner projection z from the
                    nonzeros of the inner design (centering added back as a rank-2
                    correction; ~N (4D)²/2 instead of N K² operations), banded outer GᵀG,
                    and the whole ALS of a unit's initializations in one compiled call
                    (_kernels) — the same float64 quantities, summed in a different
                    order; needs subsample = 1
    loss          : 'squared' (regression), 'multinomial' (K >= 3 classes, labels 0..K-1; predict gives the
                    K logits, predict_proba their softmax) or 'logistic' (binary classification, labels 0/1; the
                    prediction is the log-odds, predict_proba gives probabilities)
    z_max         : with loss='logistic', clip of the Newton working response (LogitBoost)
    bb_irls       : with loss='logistic', maximum IRLS iterations of the backbone
    cat_features  : indices of the columns that hold category codes (see the module docstring);
                    every other column is numeric and may contain NaN
    cat_prior     : pseudo-rows of the m-estimate ridge on the level values of a categorical
                    inner function inside the units: a level with n training rows keeps about
                    n / (n + cat_prior) of its own residual signal (10 = LightGBM's cat_smooth default)
    n_jobs        : parallel processes for the inner-CV fits (results do not depend on it)
    """

    KNOTS_BB_GRID = (16, 32, 64, 128, 256)

    def __init__(self, n_rounds: int = 300, learning_rate: float = 0.3,
                 n_knots_in: int = 8, n_knots_out: int = 8,
                 lam_in: float = 1e-2, lam_out: float = 1e-3,
                 n_als: int = 6, n_hess: int = 3, prune_tol: float = 0.05,
                 additive_stage: bool = False, n_rounds_add: int = 200,
                 val_frac: float = 0.15, patience: int = 30,
                 discrete_knots: bool = False, fs_unit: bool = False,
                 backbone: Optional[str] = None, n_knots_bb: int = 64,
                 refit: bool = False, cv_folds: int = 0, subsample: float = 1.0,
                 colsample: float = 1.0, cv_average: bool = False,
                 res_grid: Optional[list] = None, cv_grid: Optional[list] = None,
                 cv_halving: bool = False, cv_race: int = 0, init_screen: int = 0, bb_tol: float = 1e-3,
                 bb_beta_tol: float = 0.0, fast_bb: bool = False, bb_warm: bool = False,
                 n_als_prune: Optional[int] = None, prune_all_inits: bool = True,
                 cv_race_z: Optional[float] = None, patience_min: Optional[int] = None,
                 inits_per_unit: Optional[int] = None, screen_frac: Optional[float] = None,
                 screen_min: int = 2000, cv_rungs: Optional[list] = None, refit_top: Optional[int] = None,
                 bb_share_knots: bool = False, bb_basis_cap: Optional[float] = None,
                 bb_basis_max: Optional[int] = None, rank_pruned: bool = False, bb_fit_tol: float = 0.0,
                 sparse_gram: bool = False, m_max: Optional[int] = None, n_jobs: int = 1,
                 random_state: int = 0, cat_features: Optional[list] = None, cat_prior: float = 10.0,
                 loss: str = "squared", z_max: float = 4.0, bb_irls: int = 4):
        self.cat_features, self.cat_prior = cat_features, cat_prior
        if loss not in ("squared", "logistic", "multinomial"):
            raise ValueError(loss)
        self.loss, self.z_max, self.bb_irls = loss, z_max, bb_irls
        self.m_max = m_max
        self.additive_stage = additive_stage
        self.n_rounds_add = n_rounds_add
        self.n_rounds = n_rounds
        self.learning_rate = learning_rate
        self.n_knots_in = n_knots_in
        self.n_knots_out = n_knots_out
        self.lam_in = lam_in
        self.lam_out = lam_out
        self.n_als = n_als
        self.n_hess = n_hess
        self.prune_tol = prune_tol
        self.val_frac = val_frac
        self.patience = patience
        self.discrete_knots = discrete_knots
        self.fs_unit = fs_unit
        self.backbone = backbone
        self.n_knots_bb = n_knots_bb
        self.refit = refit
        self.cv_folds = cv_folds
        self.subsample = subsample
        self.colsample = colsample
        self.cv_average = cv_average
        self.res_grid = res_grid
        self.cv_grid = cv_grid
        self.cv_halving = cv_halving
        self.cv_race = cv_race
        self.init_screen = init_screen
        self.bb_tol, self.bb_beta_tol = bb_tol, bb_beta_tol
        self.fast_bb, self.bb_warm = fast_bb, bb_warm
        self.n_als_prune = n_als_prune
        self.cv_race_z, self.patience_min = cv_race_z, patience_min
        self.inits_per_unit, self.screen_frac, self.screen_min = inits_per_unit, screen_frac, screen_min
        self.cv_rungs, self.refit_top = cv_rungs, refit_top
        self.bb_share_knots, self.bb_basis_cap, self.bb_basis_max = bb_share_knots, bb_basis_cap, bb_basis_max
        self.prune_all_inits = prune_all_inits
        self.rank_pruned, self.bb_fit_tol = rank_pruned, bb_fit_tol
        self.sparse_gram = sparse_gram
        self.n_jobs = n_jobs
        self.random_state = random_state

        self.units_: List[_Unit] = []
        self.base_score_: Optional[float] = None

    # ── inner design ─────────────────────────

    # ── loss ─────────────────────────────────
    def _logistic(self) -> bool:
        return getattr(self, "loss", "squared") == "logistic"

    def _multi(self) -> bool:
        return getattr(self, "loss", "squared") == "multinomial"

    def _row_w(self, rows):
        """Weights of the given rows scaled to mean 1, or None when the fit is unweighted."""
        w = getattr(self, "_w", None)
        if w is None or len(rows) == 0:
            return None
        w = w[rows]
        return w / w.mean()

    def _base(self, y, w=None):
        if self._multi():
            p = np.clip(np.bincount(y.astype(np.int64), weights=w, minlength=self.n_classes_) / len(y), 1e-6, None)
            b = np.log(p / p.sum())
            return b - b.mean()
        if self._logistic():
            p = float(np.clip(y.mean() if w is None else (w * y).mean(), 1e-6, 1 - 1e-6))
            return float(np.log(p / (1 - p)))
        return float(y.mean() if w is None else (w * y).mean())

    def _val_rows(self, y, F, w=None):
        """Per-row validation loss: squared error, or log-loss (times the row weight)."""
        if w is not None:
            return w * self._val_rows(y, F)
        if self._multi():
            return _mlogloss_rows(y, F)
        return _logloss_rows(y, F) if self._logistic() else (y - F) ** 2

    def _val_value(self, y, F, w=None):
        """Validation curve value: RMSE, or mean log-loss."""
        if w is not None:
            return float(self._from_mse(self._val_rows(y, F, w).mean()))
        if self._multi():
            return float(_mlogloss_rows(y, F).mean())
        if self._logistic():
            return float(_logloss_rows(y, F).mean())
        return float(np.sqrt(((y - F) ** 2).mean()))

    def _to_mse(self, v):
        v = np.asarray(v)
        return v if (self._logistic() or self._multi()) else v ** 2

    def _from_mse(self, v):
        return v if (self._logistic() or self._multi()) else np.sqrt(v)

    def _cat_set(self) -> frozenset:
        return frozenset(int(p) for p in (getattr(self, "cat_features", None) or ()))

    def _setup_inner(self, X: np.ndarray):
        cat = self._cat_set()
        self.add_ = _Additive(X, self.n_knots_in, self.discrete_knots, cat)
        self.bases_, self.col_means_, self.blocks_ = self.add_.bases, self.add_.means, self.add_.blocks
        K = self.blocks_[-1]
        P = np.zeros((K, K))
        # categorical blocks: no lam_in penalty, the m-estimate ridge rr_in_ instead
        self.rr_in_ = np.zeros(K)
        for p, S in enumerate(self.add_.S):
            s, e = self.blocks_[p], self.blocks_[p + 1]
            if p in cat:
                self.rr_in_[s:e] = self.cat_prior
            else:
                P[s:e, s:e] = S
        self.P_in_ = P + 1e-6 * np.eye(K)
        # spline coefficients reproducing the (centered) identity x_p (NaN at the training median);
        # categorical blocks are filled per unit from the residual (_phd_inputs)
        Bc = self._inner_design(X)
        self.lin_coef_ = np.zeros(K)
        self.impute_ = {}
        for p in range(X.shape[1]):
            if p in cat:
                continue
            s, e = self.blocks_[p], self.blocks_[p + 1]
            Bp = Bc[:, s:e]
            x = X[:, p]
            if self.bases_[p].miss:
                nan = np.isnan(x)
                self.impute_[p] = float(np.median(x[~nan])) if (~nan).any() else 0.0
                x = np.where(nan, self.impute_[p], x)
            xp = x - x.mean()
            self.lin_coef_[s:e] = _solve_pd(Bp.T @ Bp + 1e-8 * np.eye(e - s), Bp.T @ xp)
        self._special = bool(cat) or bool(self.impute_)
        if self.sparse_gram:
            self._sp_idx, self._sp_val = self._sp_rows(X)
            self._sp_width = self.bases_[0].degree + 1
            self._sp_mean = np.concatenate(self.col_means_)
        return Bc

    def _sp_rows(self, X):
        """Nonzero columns and values of the uncentered inner design at the rows of X."""
        rows = [b.rows(X[:, p]) for p, b in enumerate(self.bases_)]
        idx = np.ascontiguousarray(np.hstack([i + self.blocks_[p] for p, (i, _) in enumerate(rows)]), dtype=np.int64)
        return idx, np.ascontiguousarray(np.hstack([v for _, v in rows]), dtype=float)

    def _sp_z(self, a):
        """z = Bc @ a from the nonzeros of the uncentered design."""
        return _kn.inner_z(self._sp_idx, self._sp_val, self._sp_mean, a)

    def _sp_normal(self, w, u, feats, cols):
        """JᵀJ and Jᵀt of the φ-step on columns `cols` (features `feats`) for J = diag(dg) Bc,
        w = dg², u = dg·t: uncentered sparse Gram plus the rank-2 centering correction."""
        slots = (self._sp_width * np.asarray(feats)[:, None] + np.arange(self._sp_width)).ravel()
        G3, SW, SU = _kn.gram_multi(self._sp_idx, self._sp_val, slots, np.ascontiguousarray(w[:, None]),
                                    np.ascontiguousarray(u[:, None]), len(self._sp_mean))
        G, sw, su = G3[:, :, 0], SW[:, 0], SU[:, 0]
        G = G[np.ix_(cols, cols)]
        G = G + G.T - np.diag(np.diag(G))
        m, sw = self._sp_mean[cols], sw[cols]
        G -= np.outer(sw, m) + np.outer(m, sw) - w.sum() * np.outer(m, m)
        return G, su[cols] - m * u.sum()

    def _inner_design(self, X: np.ndarray) -> np.ndarray:
        return self.add_.design(X)

    def _sub(self, feats):
        """Column indices, block offsets and penalties for a subset of features."""
        cols = np.concatenate([np.arange(self.blocks_[p], self.blocks_[p + 1]) for p in feats])
        blocks = np.cumsum([0] + [self.blocks_[p + 1] - self.blocks_[p] for p in feats])
        return cols, blocks, [self.add_.S[p] for p in feats]

    # ── one KA unit ──────────────────────────

    def _fit_g_rows(self, z: np.ndarray, r: np.ndarray, lam_g=None):
        """g-step; also returns a function c ↦ g'(z). With sparse_gram the outer design is
        used through its nonzeros (banded GᵀG); otherwise as _fit_g (dense, same operations)."""
        if not self.sparse_gram:
            gb, c, gz, lam = self._fit_g(z, r, lam_g)
            return gb, c, gz, lam, lambda c_: gb.deriv_c(z, c_)
        gb = _Basis1D(z, self.n_knots_out)
        i0, B, dB = gb.rows_d(z)
        GtG, Gtr = _kn.rows_gram(i0, B, r, gb.k)
        GtG = GtG + GtG.T - np.diag(np.diag(GtG))
        N = len(z)
        S = _diff_penalty(gb.k)
        lam = None
        if self.fs_unit:
            lam0 = N * self.lam_out if lam_g is None else lam_g
            c, lam = _fs_solve(GtG, Gtr, float(r @ r), N, [0, gb.k], [S], [lam0])
            lam = lam[0]
        else:
            c = _solve_pd(GtG / N + self.lam_out * S + 1e-8 * np.eye(gb.k), Gtr / N)
        return gb, c, _kn.rows_apply(i0, B, c), lam, lambda c_: _kn.rows_apply(i0, dB, c_)

    def _fit_g(self, z: np.ndarray, r: np.ndarray, lam_g=None):
        gb = _Basis1D(z, self.n_knots_out)
        G = gb(z)
        N = len(z)
        S = _diff_penalty(G.shape[1])
        if self.fs_unit:
            lam0 = N * self.lam_out if lam_g is None else lam_g
            c, lam = _fs_solve(G.T @ G, G.T @ r, float(r @ r), N, [0, G.shape[1]], [S], [lam0])
            return gb, c, G @ c, lam[0]
        A = G.T @ G / N + self.lam_out * S + 1e-8 * np.eye(G.shape[1])
        c = _solve_pd(A, G.T @ r / N)
        return gb, c, G @ c, None

    def _inits(self, Bc: np.ndarray, X: np.ndarray, r: np.ndarray, BtB: np.ndarray):
        N = len(r)
        if self.fs_unit:
            D = X.shape[1]
            a0, lam = _fs_solve(BtB, Bc.T @ r, float(r @ r), N, self.blocks_, self.add_.S,
                                np.full(D, N * self.lam_in), ranks=self.add_.ranks)
            self._lam_add = lam
            inits = [a0]
        else:
            cho = getattr(self, "_add_cho", None)
            if cho is not None and cho[0] is BtB:
                # the matrix is the same every round: factor cached by _fit_core, Bcᵀr from the nonzeros
                inits = [cho_solve(cho[1], _kn.design_t_vec(self._sp_idx, self._sp_val, self._sp_mean, r) / N)]
            elif self._logistic() or self._multi() or getattr(self, "_weighted", False):
                # weighted additive fit of the working response (weights h) on the inputs drawn for this
                # unit (the unit uses no others), from the nonzeros: O(N (4 m)^2) per round, not O(N (4 D)^2)
                sw = self._sw
                feats = getattr(self, "_feats_now", None)
                feats = np.arange(X.shape[1]) if feats is None else np.asarray(feats)
                cols = np.concatenate([np.arange(self.blocks_[p], self.blocks_[p + 1]) for p in feats])
                G, rhs = self._sp_normal(sw, sw * r, feats, cols)
                Neff = float(sw.sum())
                P = self.lam_in * self.P_in_[np.ix_(cols, cols)] + np.diag(self.rr_in_[cols]) / N
                a0 = np.zeros(len(self.lin_coef_))
                a0[cols] = _solve_pd(G / Neff + P, rhs / Neff)
                inits = [a0]
            else:
                inits = [_solve_pd(BtB / N + self._pen_add(N), Bc.T @ r / N)]
        if self.n_hess > 0 and X.shape[1] > 1:
            if self._logistic() or self._multi() or getattr(self, "_weighted", False):
                r = self._sw * r                # the (clipped, weighted) gradient y - p
            X, lin = self._phd_inputs(X, r) if getattr(self, "_special", False) else (X, self.lin_coef_)
            Xc = X - X.mean(axis=0)
            rc = r - r.mean()
            M = (Xc * rc[:, None]).T @ Xc / N
            w, V = np.linalg.eigh(M)
            for idx in np.argsort(-np.abs(w))[:self.n_hess]:
                v = V[:, idx]
                a = np.zeros_like(self.lin_coef_)
                for p in range(X.shape[1]):
                    s, e = self.blocks_[p], self.blocks_[p + 1]
                    a[s:e] = v[p] * lin[s:e]
                inits.append(a)
        return inits

    def _pen_add(self, N):
        """Penalty of the additive fits (unit initialization, additive stage) on the per-row
        scale: lam_in P plus the categorical m-estimate ridge, cat_prior rows of weight 1."""
        P = self.lam_in * self.P_in_
        if self.rr_in_.any():
            P = P + np.diag(self.rr_in_) / N
        return P

    def _phd_inputs(self, X, r):
        """Numeric stand-in of X for the principal Hessian directions and the coefficients that
        reproduce it: NaN at the training median; a categorical column as the m-estimate of the
        residual mean of its level (shrunk by cat_prior rows), standardized."""
        X, lin = X.copy(), self.lin_coef_.copy()
        for p, med in self.impute_.items():
            col = X[:, p]
            col[np.isnan(col)] = med
        rc = r - r.mean()
        for p in sorted(self._cat_set()):
            b, s = self.bases_[p], self.blocks_[p]
            pos, seen = b.position(X[:, p])
            sums = np.bincount(pos[seen], weights=rc[seen], minlength=b.k)
            enc = sums / (np.bincount(pos[seen], minlength=b.k) + self.cat_prior)
            x = np.where(seen, enc[pos], 0.0)
            mu, sd = x.mean(), x.std()
            if sd > 0:
                X[:, p], lin[s:s + b.k] = (x - mu) / sd, (enc - mu) / sd
            else:
                X[:, p], lin[s:s + b.k] = 0.0, 0.0
        return X, lin

    def _als(self, Bc, r, a, feats, n_iter, lam=None):
        """Alternate g-step / Gauss–Newton φ-step, updating only the inner blocks of `feats`."""
        N = len(r)
        best = (np.inf, None)
        cols, blocks, S_sub = self._sub(feats)
        a = a.copy()
        a[np.setdiff1d(np.arange(len(a)), cols)] = 0.0
        sparse = self.sparse_gram
        Ps = self.P_in_[np.ix_(cols, cols)]
        if self.fs_unit and lam is None:
            lam = np.full(len(feats), N * self.lam_in)
        lam_g = None
        if sparse:
            z = self._sp_z(a)
        else:
            Bs = Bc[:, cols]
            z = Bs @ a[cols]
        sd = z.std()
        if not np.isfinite(sd) or sd < 1e-10:
            return best
        a, z = a / sd, z / sd
        for it in range(n_iter):
            gb, c, gz, lam_g, dg_of = self._fit_g_rows(z, r, lam_g)
            loss = float(((r - gz) ** 2).mean())
            if loss < best[0]:
                u = _Unit(a.copy(), gb, c.copy(), fast=sparse)
                u.lam = None if lam is None else dict(zip(feats, lam))
                best = (loss, u)
            if it == n_iter - 1:
                break
            dg = dg_of(c)
            target = r - gz + dg * z
            if sparse:
                JtJ, Jtt = self._sp_normal(dg * dg, dg * target, feats, cols)
            else:
                J = dg[:, None] * Bs
                JtJ, Jtt = J.T @ J, J.T @ target
            if self.fs_unit:
                a_s, lam = _fs_solve(JtJ, Jtt, float(target @ target), N,
                                     blocks, S_sub, lam, n_iter=3, ranks=[self.add_.ranks[p] for p in feats])
            else:
                A = JtJ / N + self.lam_in * Ps
                rr = self.rr_in_[cols]
                if rr.any():
                    # categorical m-estimate ridge: cat_prior rows of the average weight dg²
                    A = A + np.diag(rr) * float((dg * dg).sum()) / N ** 2
                a_s = _solve_pd(A, Jtt / N)
            if sparse:
                a_full = np.zeros_like(a)
                a_full[cols] = a_s
                z_new = self._sp_z(a_full)
            else:
                z_new = Bs @ a_s
            sd = z_new.std()
            if not np.isfinite(sd) or sd < 1e-10:
                break
            a = np.zeros_like(a)
            a[cols] = a_s / sd
            z = z_new / sd
        return best

    def _fit_unit(self, Bc, X, r, BtB):
        D = X.shape[1]
        all_feats = np.arange(D)
        m_max = getattr(self, "m_max", None)
        D_cap = D if m_max is None else min(D, int(m_max))
        if self.colsample < 1.0 or D_cap < D:
            n_f = max(1, int(round(self.colsample * D_cap)))
            all_feats = np.sort(self._rng.choice(D, n_f, replace=False))
        best = (np.inf, None)
        self._feats_now = all_feats
        inits = self._inits(Bc, X, r, BtB)
        k = getattr(self, "inits_per_unit", None)
        if k is not None and k < len(inits):
            m = getattr(self, "_round_", 0)
            if k == 1:
                inits = [inits[m % len(inits)]]
            else:
                h = inits[1:]
                inits = [inits[0]] + [h[(m + j) % len(h)] for j in range(k - 1)]
        if self.init_screen > 0 and len(inits) > 1 and not self.fs_unit:
            # screen every initialization with a few ALS iterations, finish only the best
            screened = [self._als(Bc, r, a0, all_feats, self.init_screen) for a0 in inits]
            screened = [c for c in screened if c[1] is not None]
            if not screened:
                return best
            lead = min(screened, key=lambda c: c[0])
            inits = [lead[1].a]
        if not self.prune_all_inits:
            # finish every initialization, prune and refit only the best one
            done = []
            for i, a0 in enumerate(inits):
                lam0 = self._lam_add.copy() if (self.fs_unit and i == 0) else None
                c = self._als(Bc, r, a0, all_feats, self.n_als, lam0)
                if c[1] is not None:
                    done.append(c)
            if not done:
                return best
            inits = [None]
            lead = min(done, key=lambda c: c[0])
        if self.sparse_gram and not self.fs_unit and inits[0] is not None:
            return self._fit_unit_nb(r, np.array(inits), all_feats)
        for i, a0 in enumerate(inits):
            if a0 is None:
                cand = lead
            else:
                lam0 = self._lam_add.copy() if (self.fs_unit and i == 0) else None
                cand = self._als(Bc, r, a0, all_feats, self.n_als, lam0)
            if cand[1] is None:
                continue
            if self.prune_tol > 0:
                # inner-support pruning: drop features whose φ carries < prune_tol
                # of the unit's inner variance, then refit on the kept support
                a = cand[1].a
                v = np.array([np.var(Bc[:, s:e] @ a[s:e])
                              for s, e in zip(self.blocks_[:-1], self.blocks_[1:])])
                keep = np.where(v >= self.prune_tol * v.sum())[0]
                keep = keep[np.isin(keep, all_feats)]
                if 0 < len(keep) < len(all_feats):
                    lam_k = None if cand[1].lam is None else np.array([cand[1].lam[p] for p in keep])
                    cand = self._als(Bc, r, a, keep, self._n_als_prune(), lam_k)
            if cand[1] is not None and cand[0] < best[0]:
                best = cand
        return best

    def _fit_unit_nb(self, r, A0, feats):
        """Compiled unit fit (_kernels.fit_unit): ALS of the initializations A0 (rows) on
        `feats` — on a window of the training rows with screen_frac —, support pruning, refit,
        lowest training loss."""
        N, w0, w1 = len(r), 0, 0
        frac = getattr(self, "screen_frac", None)
        if frac:
            n_s = max(getattr(self, "screen_min", 2000), int(frac * N))
            if n_s < N:
                w0 = int(self._rng_screen.integers(0, N - n_s + 1))
                w1 = w0 + n_s
        deg = 3
        loss, a, t, k, c = _kn.fit_unit(self._sp_idx, self._sp_val, self._sp_mean, r,
                                        np.ascontiguousarray(self._sw, dtype=float), A0,
                                        np.asarray(feats, np.int64), np.asarray(self.blocks_, np.int64),
                                        self.P_in_, self.lam_in, self.lam_out,
                                        np.linspace(0, 1, self.n_knots_out + 2), self.n_als,
                                        self._n_als_prune(), self.prune_tol, w0, w1, deg,
                                        getattr(self, "refit_top", None) or 0,
                                        bool(getattr(self, "rank_pruned", False)), self.rr_in_)
        if not np.isfinite(loss):
            return (np.inf, None)
        u = _Unit(a, _Basis1D.from_knots(t[:k + deg + 1].copy(), deg), c[:k].copy(), fast=True)
        u.lam = None
        return (float(loss), u)

    def _n_als_prune(self):
        return getattr(self, "n_als_prune", None) or self.n_als

    # ── backbone ─────────────────────────────

    def _fit_backbone(self, X, r, n_knots, warm=None, w=None):
        """warm = (previous backbone, its smoothing parameters): start from those, rescaled.
        w: row weights with mean 1."""
        self.bb_ = _Additive(X, n_knots, self.discrete_knots, self._cat_set())
        B = self.bb_.design(X)
        N = len(r)
        lam0 = np.full(X.shape[1], N * 1e-3)
        if warm is not None:
            prev, lam_prev = warm
            ratio = np.array([b.k / a.k for a, b in zip(prev.bases, self.bb_.bases)], float)
            lam0 = lam_prev * N * ratio ** 3
        if w is None:
            BtB, Btr, rr = B.T @ B, B.T @ r, float(r @ r)
        else:
            Bw = B * w[:, None]
            BtB, Btr, rr = Bw.T @ B, Bw.T @ r, float(r @ (w * r))
        beta, lam = _fs_solve(BtB, Btr, rr, N, self.bb_.blocks, self.bb_.S,
                              lam0, n_iter=100,
                              tol=self.bb_tol, beta_tol=self.bb_beta_tol,
                              fast_inv=getattr(self, "fast_bb", False),
                              fit_tol=getattr(self, "bb_fit_tol", 0.0), ranks=self.bb_.ranks)
        self.bb_beta_, self.bb_lam_ = beta, lam / N
        return B @ beta

    def _fit_backbone_logit(self, X, y, base, n_knots, warm=None, sw=None):
        """Logistic additive P-spline backbone with offset base: penalized IRLS, every iteration a
        Fellner-Schall fit of the working response clipped to |.| <= z_max (at most bb_irls iterations;
        Fellner-Schall iterations 100 in the first, 10 in the later ones, warm-started)."""
        self.bb_ = _Additive(X, n_knots, self.discrete_knots, self._cat_set())
        B = self.bb_.design(X)
        N = len(y)
        lam = np.full(X.shape[1], N * 1e-3)
        if warm is not None:
            prev, lam_prev = warm
            ratio = np.array([b.k / a.k for a, b in zip(prev.bases, self.bb_.bases)], float)
            lam = lam_prev * N * ratio ** 3
        eta = np.zeros(N)
        beta = np.zeros(B.shape[1])
        for it in range(max(1, int(getattr(self, "bb_irls", 4)))):
            p = _sigmoid(base + eta)
            w = np.maximum(p * (1 - p), 1e-6)
            # working response clipped like the units' (separable data would otherwise blow it up);
            # after the first iteration the smoothing parameters start from the previous ones
            zeta = eta + np.clip((y - p) / w, -self.z_max, self.z_max)
            if sw is not None:
                w = w * sw
            Bw = B * w[:, None]
            beta, lam = _fs_solve(Bw.T @ B, Bw.T @ zeta, float(zeta @ (w * zeta)), N, self.bb_.blocks, self.bb_.S,
                                  lam, n_iter=100 if it == 0 else 10, tol=self.bb_tol, beta_tol=self.bb_beta_tol,
                                  fast_inv=getattr(self, "fast_bb", False), fit_tol=getattr(self, "bb_fit_tol", 0.0),
                                  ranks=self.bb_.ranks)
            eta_new = B @ beta
            done = float(np.max(np.abs(eta_new - eta))) < 1e-3
            eta = eta_new
            if done:
                break
        self.bb_beta_, self.bb_lam_ = beta, lam / N
        return eta

    def _fit_backbone_multi(self, X, y, base, n_knots, warm=None, sw=None):
        """Multinomial additive P-spline backbone, one additive predictor per class, with offsets base:
        penalized IRLS with the diagonal of the softmax Hessian scaled by K/(K-1); every iteration one
        Fellner-Schall fit per class of its working response clipped to |.| <= z_max (at most bb_irls
        iterations; Fellner-Schall iterations 100 in the first, 10 in the later ones, warm-started)."""
        self.bb_ = _Additive(X, n_knots, self.discrete_knots, self._cat_set())
        B = self.bb_.design(X)
        N, K = len(y), self.n_classes_
        Y = np.eye(K)[y.astype(np.int64)]
        c = K / (K - 1.0)
        lam = np.full((K, X.shape[1]), N * 1e-3)
        if warm is not None:
            prev, lam_prev = warm
            ratio = np.array([b.k / a.k for a, b in zip(prev.bases, self.bb_.bases)], float)
            lam = lam_prev * N * ratio ** 3
        eta = np.zeros((N, K))
        beta = np.zeros((B.shape[1], K))
        for it in range(max(1, int(getattr(self, "bb_irls", 4)))):
            P = _softmax(base + eta)
            eta_new = np.empty_like(eta)
            for k in range(K):
                w = np.maximum(c * P[:, k] * (1 - P[:, k]), 1e-6)
                zeta = eta[:, k] + np.clip((Y[:, k] - P[:, k]) / w, -self.z_max, self.z_max)
                if sw is not None:
                    w = w * sw
                Bw = B * w[:, None]
                beta[:, k], lam[k] = _fs_solve(Bw.T @ B, Bw.T @ zeta, float(zeta @ (w * zeta)), N, self.bb_.blocks,
                                               self.bb_.S, lam[k], n_iter=100 if it == 0 else 10, tol=self.bb_tol,
                                               beta_tol=self.bb_beta_tol, fast_inv=getattr(self, "fast_bb", False),
                                               fit_tol=getattr(self, "bb_fit_tol", 0.0), ranks=self.bb_.ranks)
                eta_new[:, k] = B @ beta[:, k]
            done = float(np.max(np.abs(eta_new - eta))) < 1e-3
            eta = eta_new
            if done:
                break
        self.bb_beta_, self.bb_lam_ = beta, lam / N
        return eta

    def _select_backbone(self, Xtr, rtr, Xva, rva, nk, base=None, w=None, wv=None):
        """Fit the backbone (choosing its resolution on (Xva, rva) when nk == 'auto');
        returns everything _fit_core needs, so inner-CV candidates can share it.
        base given (loss='logistic'): rtr, rva are the labels and base the log-odds offset.
        w, wv: weights of the training and validation rows (mean 1) or None."""
        avg = (lambda v: float(np.mean(v))) if wv is None else (lambda v: float(np.mean(wv * v)))
        if nk == "auto":
            fits, score = {}, {}
            warm = None
            for k in self._bb_grid(Xtr):
                if base is None:
                    self._fit_backbone(Xtr, rtr, k, warm, w)
                elif self._multi():
                    self._fit_backbone_multi(Xtr, rtr, base, k, warm, w)
                else:
                    self._fit_backbone_logit(Xtr, rtr, base, k, warm, w)
                if getattr(self, "bb_warm", False):
                    warm = (self.bb_, self.bb_lam_)
                fits[k] = (self.bb_, self.bb_beta_, self.bb_lam_)
                if base is None:
                    score[k] = avg((rva - self._backbone_predict(Xva)) ** 2)
                elif self._multi():
                    score[k] = avg(_mlogloss_rows(rva, base + self._backbone_predict(Xva)))
                else:
                    score[k] = avg(_logloss_rows(rva, base + self._backbone_predict(Xva)))
            nk = min(score, key=score.get)
            self.bb_, self.bb_beta_, self.bb_lam_ = fits[nk]
        else:
            if base is None:
                self._fit_backbone(Xtr, rtr, nk, w=w)
            elif self._multi():
                self._fit_backbone_multi(Xtr, rtr, base, nk, sw=w)
            else:
                self._fit_backbone_logit(Xtr, rtr, base, nk, sw=w)
            score = {}
        return dict(bb=self.bb_, beta=self.bb_beta_, lam=self.bb_lam_, knots=nk, scores=score)

    def _bb_grid(self, X):
        """Backbone resolutions to try: KNOTS_BB_GRID without those whose total basis size
        (≈ (knots + 4) per numeric column + the levels of the categorical ones) exceeds
        bb_basis_cap × rows or bb_basis_max; the coarsest stays."""
        N, D = X.shape
        lim = np.inf
        if getattr(self, "bb_basis_cap", None):
            lim = min(lim, self.bb_basis_cap * N)
        if getattr(self, "bb_basis_max", None):
            lim = min(lim, self.bb_basis_max)
        cat = self._cat_set()
        n_lev = sum(len(np.unique(_cat_codes(X[:, p]))) for p in cat)
        grid = [k for k in self.KNOTS_BB_GRID if (D - len(cat)) * (k + 4) + n_lev <= lim]
        return grid or [self.KNOTS_BB_GRID[0]]

    def _backbone_predict(self, X):
        return self.bb_.design(X) @ self.bb_beta_

    # ── boosting ─────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = False, sample_weight=None, splits=None,
            memo: Optional[dict] = None) -> "KAUnitBoost":
        """sample_weight: positive row weights. splits: list of (training rows, validation rows) used instead of
        the random inner folds. memo: dict(names=[settings that cv_grid varies], fits={}, bb={}) shared by fit
        calls on the same data that differ only in cv_grid."""
        self._w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        try:
            return self._fit(X, y, verbose, splits, memo)
        finally:
            self._w = None

    def _fit(self, X, y, verbose, splits, memo):
        if self._logistic():
            y = np.asarray(y, dtype=float)
            if not np.all((y == 0) | (y == 1)):
                raise ValueError("loss='logistic' needs labels 0/1")
        if self._multi():
            y = np.asarray(y)
            if y.dtype.kind not in "iu" and not np.all(y == np.round(y)):
                raise ValueError("loss='multinomial' needs integer class codes 0..K-1")
            y = y.astype(np.int64)
            if y.min() < 0:
                raise ValueError("loss='multinomial' needs integer class codes 0..K-1")
            self.n_classes_ = int(y.max()) + 1
            if self.n_classes_ < 3:
                raise ValueError("loss='multinomial' needs at least 3 classes (use loss='logistic' for two)")
        rng = np.random.default_rng(self.random_state)
        self.members_, self._bb_pre = None, None
        N = len(y)
        idx = rng.permutation(N)
        n_val = int(round(self.val_frac * N)) if self.val_frac > 0 else 0
        va, tr = idx[:n_val], idx[n_val:]
        self.info_ = {}
        cands = [None, "fs"] if self.backbone == "auto" else [self.backbone]
        if self.cv_folds > 1 or splits is not None:
            return self._fit_cv(X, y, idx, cands, verbose, splits, memo)
        if not n_val:
            self._fit_core(X, y, idx, va, cands[-1], self.n_rounds, self.n_rounds_add, verbose)
            return self
        runs = {}
        self._bb_knots_fixed = None
        for bb in cands:
            self._fit_core(X, y, tr, va, bb, self.n_rounds, self.n_rounds_add, verbose)
            runs[bb] = (min(self.val_curve_), len(self.units_), self._n_add_kept(), self.val_curve_,
                        getattr(self, "knots_bb_", None) if bb == "fs" else None)
        pick = min(runs, key=lambda b: runs[b][0])
        _, m_units, m_add, curve, knots = runs[pick]
        self.info_.update(bb_pick=str(pick), val_by_bb={str(b): v[0] for b, v in runs.items()},
                          units_first_pass=m_units, knots_bb=knots)
        self._bb_knots_fixed = knots
        if self.refit:
            # same stage lengths, all training data, no held-out split
            self._fit_core(X, y, idx, va[:0], pick, m_units - m_add, m_add, verbose)
            self.val_curve_ = curve
        elif pick != cands[-1]:
            self._fit_core(X, y, tr, va, pick, self.n_rounds, self.n_rounds_add, verbose)
        self._bb_knots_fixed = None
        return self

    def _fit_cv(self, X, y, idx, cands, verbose, splits=None, memo=None):
        """Inner K-fold CV picks the backbone option, the unit resolution (res_grid), the
        backbone resolution and the number of units from the fold-averaged validation curve;
        then either one model is refit on all data or the K fold models are averaged."""
        if self.cv_grid:
            grid = [tuple(sorted(g.items())) for g in self.cv_grid]
        elif self.res_grid:
            grid = [(("n_knots_in", a), ("n_knots_out", b)) for a, b in self.res_grid]
        else:
            grid = [()]
        cands = [(bb, g) for bb in cands for g in grid]
        if splits is None:
            folds = np.array_split(idx, self.cv_folds)
            splits = [(np.concatenate([f for j, f in enumerate(folds) if j != k]), folds[k])
                      for k in range(self.cv_folds)]
        n_folds = len(splits)
        from joblib import Parallel, delayed, effective_n_jobs
        n_jobs = effective_n_jobs(self.n_jobs)          # None -> 1, -1 -> every available core
        curves = {c: [] for c in cands}
        members = {c: [] for c in cands}
        kscore = {}

        def run(jobs):
            procs = min(n_jobs, len(jobs))
            if procs > 1:                       # cores beyond one per fit go to the threads of the unit fits
                return Parallel(n_jobs=procs)(delayed(_threaded)(n_jobs // procs, f, a) for f, a in jobs)
            return [_threaded(n_jobs, f, a) for f, a in jobs]

        def fit_members(todo):
            """Fits of (candidate, fold, stop, paused member or None); with memo, a fit made by an earlier call
            is taken from there (the candidate is identified by its effective settings)."""
            args = [(self, X, y, splits[k][0], splits[k][1], c, verbose, bb_pre[k], R, prev)
                    for c, k, R, prev in todo]
            if memo is None:
                return run([(_cv_member, a) for a in args])
            keys = [(c[0], tuple(dict(c[1]).get(q, getattr(self, q)) for q in memo["names"]), k, R)
                    for c, k, R, _ in todo]
            new = [i for i, key in enumerate(keys) if key not in memo["fits"]]
            for i, m in zip(new, run([(_cv_member, args[i]) for i in new])):
                memo["fits"][keys[i]] = m
            return [memo["fits"][key] for key in keys]

        # one backbone per inner fold, shared by the candidates that use it and fitted when the
        # first of them reaches that fold (none is fitted for folds no backbone candidate runs on).
        # bb_share_knots:
        # the resolution is chosen on the first fold and reused on the others, which are
        # fitted only when a backbone candidate reaches them
        bb_pre = [None if memo is None else memo["bb"].get(k) for k in range(n_folds)]
        need_bb = any(c[0] == "fs" for c in cands)
        share = need_bb and getattr(self, "bb_share_knots", False) and self.n_knots_bb == "auto"
        tag = lambda c: f"{c[0]}|" + ",".join(f"{k}={v}" for k, v in c[1])

        def backbones(ks):
            ks = [k for k in ks if bb_pre[k] is None]
            mdl = self
            if share and bb_pre[0] is not None:
                mdl = copy.copy(self)
                mdl.n_knots_bb = bb_pre[0]["knots"]
            for k, b in zip(ks, run([(_cv_backbone, (mdl, X, y, splits[k][0], splits[k][1])) for k in ks])):
                bb_pre[k] = b
                if memo is not None:
                    memo["bb"][k] = b

        # cv_race: all candidates on the first fold, then only the best cv_race finalists on
        # the remaining folds (two parallel stages); cv_halving: keep the better half after
        # every fold (one stage per fold)
        survivors, dropped = list(cands), []
        if self.cv_race:
            fold_groups = [[0], list(range(1, n_folds))][:n_folds]
        elif self.cv_halving:
            fold_groups = [[k] for k in range(n_folds)]
        else:
            fold_groups = [list(range(n_folds))]
        rungs = list(getattr(self, "cv_rungs", None) or []) if self.cv_race else []
        for gi, ks in enumerate(fold_groups):
            if any(c[0] == "fs" for c in survivors):
                backbones(ks)
            if gi == 0 and rungs:
                # first fold in rungs: pause, drop the candidates that trail, resume the others
                k, part, alive = ks[0], {}, list(survivors)
                for R, z_r in rungs + [(None, None)]:
                    todo = [c for c in alive if c not in part or part[c]._state is not None]
                    res = fit_members([(c, k, R, part.get(c)) for c in todo])
                    part.update(zip(todo, res))
                    if R is not None and len(alive) > 1:
                        lead = min(alive, key=lambda c: part[c]._val_sq_.mean())
                        for c in [c for c in alive if c != lead]:
                            d = part[c]._val_sq_ - part[lead]._val_sq_
                            if d.mean() / max(d.std(ddof=1) / np.sqrt(len(d)), 1e-300) > z_r:
                                alive.remove(c)
                dropped += [c for c in survivors if c not in alive]
                out = [(c, part[c]) for c in survivors]
                survivors = alive
            else:
                todo = [(c, k, None, None) for k in ks for c in survivors]
                out = [(t[0], m) for t, m in zip(todo, fit_members(todo))]
            for c, m in out:
                m = copy.copy(m)            # a paused fit in memo keeps its state for the next race
                m._state = None
                curves[c].append(self._to_mse(m.val_curve_))
                members[c].append(m)
                for kn, v in m._bb_scores_.items():
                    kscore[kn] = kscore.get(kn, 0.0) + v
            if (self.cv_race or self.cv_halving) and len(survivors) > 1 and ks[-1] < n_folds - 1:
                score = {c: np.mean([v.min() for v in curves[c]]) for c in survivors}
                n_keep = self.cv_race if self.cv_race else (len(survivors) + 1) // 2
                keep = sorted(survivors, key=score.get)[:n_keep]
                if self.cv_race and getattr(self, "cv_race_z", None) is not None and len(keep) > 1:
                    # paired test on the validation rows run so far (same rows for every candidate)
                    sq = {c: np.concatenate([m._val_sq_ for m in members[c]]) for c in keep}
                    tstat = {}
                    for c in keep[1:]:
                        d = sq[c] - sq[keep[0]]
                        tstat[c] = float(d.mean() / max(d.std(ddof=1) / np.sqrt(len(d)), 1e-300))
                    keep = [keep[0]] + [c for c in keep[1:] if tstat[c] <= self.cv_race_z]
                    self.info_["race_t"] = {tag(c): t for c, t in tstat.items()}
                dropped += [c for c in survivors if c not in keep]
                survivors = keep
        mean = {}
        for c in survivors:
            cs = curves[c]
            L = max(len(v) for v in cs)
            mean[c] = np.mean([np.r_[v, np.full(L - len(v), v[-1])] for v in cs], axis=0)
        pick = min(mean, key=lambda c: mean[c].min())
        bb, g = pick
        M = int(np.argmin(mean[pick]))
        knots = (min(kscore, key=kscore.get) if (bb == "fs" and kscore) else self.n_knots_bb)
        for k, v in g:
            setattr(self, k, v)
        self.val_curve_ = list(self._from_mse(mean[pick]))
        self.info_.update(cpu_bb=float(sum(b["cpu"] for b in bb_pre if b is not None)))
        self.info_.update(n_cv_fits=sum(len(v) for v in curves.values()),
                          cpu_cv=float(sum(m._cpu for ms in members.values() for m in ms)
                                       + sum(b["cpu"] for b in bb_pre if b is not None)))
        self.info_.update(bb_pick=str(bb), grid_pick=dict(g),
                          val_by_cand={tag(c): float(self._from_mse(v.min())) for c, v in mean.items()})
        if getattr(self, "keep_cv_detail", False):
            # everything the inner CV produced, for offline study of the selection rules
            self.cv_detail_ = dict(cands=[tag(c) for c in cands], finalists=[tag(c) for c in survivors],
                                   curves={tag(c): curves[c] for c in cands},
                                   cpu={tag(c): [m._cpu for m in members[c]] for c in cands},
                                   val_sq0={tag(c): members[c][0]._val_sq_ for c in cands},
                                   members={tag(c): members[c] for c in survivors},
                                   cpu_bb=[b["cpu"] if b is not None else 0.0 for b in bb_pre])
        if self.cv_average:
            self.members_ = members[pick]
            self.info_.update(units_cv=[len(m.units_) for m in self.members_],
                              knots_bb=[getattr(m, "knots_bb_", None) for m in self.members_]
                              if bb == "fs" else None)
            self.units_ = [u for m in self.members_ for u in m.units_]
            return self
        self._bb_knots_fixed = knots if bb == "fs" else None
        self._fit_core(X, y, idx, idx[:0], bb, M, 0, verbose)
        self._bb_knots_fixed = None
        self.val_curve_ = list(self._from_mse(mean[pick]))
        self.info_.update(units_cv=M, knots_bb=knots if bb == "fs" else None)
        return self

    def _n_add_kept(self):
        return sum(isinstance(u, _AddUnit) for u in self.units_)

    def _fit_core(self, X, y, tr, va, backbone, n_rounds, n_rounds_add, verbose=False,
                  stop_at=None, state=None):
        """stop_at: pause before round stop_at (the boosting state is kept in self._state);
        state: resume from such a state — the fit then equals an uninterrupted one."""
        n_val = len(va)
        self._state = None
        Xtr, ytr = X[tr], y[tr]
        w_tr, w_va = self._row_w(tr), self._row_w(va)
        self._weighted = w_tr is not None
        self.backbone_used_ = backbone
        if self.sparse_gram and self.subsample < 1.0:
            raise ValueError("sparse_gram needs subsample = 1")

        logit = self._logistic()
        multi = self._multi()
        if (logit or multi) and (not self.sparse_gram or self.fs_unit or self.subsample < 1.0 or self.additive_stage):
            raise ValueError(f"loss='{self.loss}' needs sparse_gram, fs_unit=False, subsample=1 and no additive stage")
        if w_tr is not None and (not self.sparse_gram or self.fs_unit or self.subsample < 1.0 or self.additive_stage):
            raise ValueError("sample_weight needs sparse_gram, fs_unit=False, subsample=1 and no additive stage")
        Bc = self._setup_inner(Xtr)
        BtB = Bc.T @ Bc
        self._add_cho = None
        self._sw = np.ones(len(tr)) if w_tr is None else w_tr          # row weights of the unit fits (Newton weights with loss='logistic')
        if self.sparse_gram and not self.fs_unit and not logit and not multi and w_tr is None:
            try:
                self._add_cho = (BtB, cho_factor(BtB / len(tr) + self._pen_add(len(tr))))
            except np.linalg.LinAlgError:
                pass
        self._rng = np.random.default_rng(self.random_state + 1)
        self._rng_screen = np.random.default_rng(self.random_state + 2)
        self.base_score_ = self._base(ytr, w_tr)
        if multi:
            F = np.tile(self.base_score_, (len(tr), 1))
            Ytr = np.eye(self.n_classes_)[ytr]
            hc = self.n_classes_ / (self.n_classes_ - 1.0)
        else:
            F = np.full(len(tr), self.base_score_)
        if backbone == "fs":
            pre = getattr(self, "_bb_pre", None)
            if pre is None:
                # backbone resolution chosen on the held-out split (refit reuses the choice)
                nk = self.n_knots_bb
                if nk == "auto":
                    nk = getattr(self, "_bb_knots_fixed", None) or ("auto" if n_val else 64)
                if logit or multi:
                    pre = self._select_backbone(Xtr, ytr, X[va], y[va], nk, base=self.base_score_, w=w_tr, wv=w_va)
                else:
                    pre = self._select_backbone(Xtr, ytr - self.base_score_, X[va],
                                                y[va] - self.base_score_, nk, w=w_tr, wv=w_va)
            self.bb_, self.bb_beta_, self.bb_lam_ = pre["bb"], pre["beta"], pre["lam"]
            self.knots_bb_ = pre["knots"]
            if pre["scores"]:
                self._bb_scores_ = pre["scores"]
            F = F + self._backbone_predict(Xtr)
        if n_val:
            Bv = self._inner_design(X[va])
            if self.sparse_gram:
                sp_v = self._sp_rows(X[va])
            Fv = np.tile(self.base_score_, (n_val, 1)) if multi else np.full(n_val, self.base_score_)
            if backbone == "fs":
                Fv = Fv + self._backbone_predict(X[va])

        self.units_, self.val_curve_ = [], []
        best_val, best_m, wait = np.inf, 0, 0
        best_F, best_Fv = F.copy(), (Fv.copy() if n_val else None)
        N_tr = len(tr)
        if n_val:
            v = self._val_value(y[va], Fv, w_va)
            self.val_curve_.append(v)
            best_val = v
        m0, paused = 0, False
        if state is not None:
            F, Fv, best_F, best_Fv = (state[k].copy() for k in ("F", "Fv", "best_F", "best_Fv"))
            self.units_, self.val_curve_ = list(state["units"]), list(state["val_curve"])
            best_val, best_m, wait, m0 = state["best_val"], state["best_m"], state["wait"], state["m"]
            self._rng.bit_generator.state = state["rng"]
            self._rng_screen.bit_generator.state = state["rng_screen"]
        # stage 1 (optional): additive P-spline rounds; stage 2: KA units
        stages = (["add", "ka"] if self.additive_stage else ["ka"])
        if (stop_at is not None or state is not None) and (self.additive_stage or not n_val):
            raise ValueError("pausing needs a validation split and no additive stage")
        for stage in stages:
            if n_val and stage == "ka" and self.additive_stage and len(self.units_) > best_m:
                # after the additive stage: go back to its best round
                self.units_ = self.units_[:best_m]
                F, Fv, wait = best_F.copy(), best_Fv.copy(), 0
            n_max = n_rounds if stage == "ka" else n_rounds_add
            A_add = (BtB / N_tr + self._pen_add(N_tr)) if stage == "add" else None
            for m in range(m0, n_max):
                if stop_at is not None and m >= stop_at:
                    paused = True
                    break
                self._round_ = m
                if multi:
                    # one Newton step per class at the probabilities of the start of the round
                    P = _softmax(F)
                    new = []
                    for k in range(self.n_classes_):
                        h = np.maximum(hc * P[:, k] * (1.0 - P[:, k]), 1e-6)
                        self._sw = h if w_tr is None else h * w_tr
                        r = np.clip((Ytr[:, k] - P[:, k]) / h, -self.z_max, self.z_max)
                        loss, unit = self._fit_unit(Bc, Xtr, r, BtB)
                        if unit is None:
                            break
                        unit.cls = k
                        new.append(unit)
                    if len(new) < self.n_classes_:
                        break
                    for unit in new:
                        self.units_.append(unit)
                        fast = self.sparse_gram and getattr(unit, "fast", False)
                        F[:, unit.cls] += self.learning_rate * (unit.g(self._sp_z(unit.a)) if fast
                                                                 else unit.predict_from_B(Bc))
                        if n_val:
                            Fv[:, unit.cls] += self.learning_rate * (
                                unit.g(_kn.inner_z(sp_v[0], sp_v[1], self._sp_mean, unit.a)) if fast
                                else unit.predict_from_B(Bv))
                    if n_val:
                        v = self._val_value(y[va], Fv, w_va)
                        self.val_curve_.append(v)
                        if v < best_val - 1e-12:
                            best_val, best_m, wait = v, len(self.units_), 0
                            best_F, best_Fv = F.copy(), Fv.copy()
                        else:
                            wait += 1
                            pmin = getattr(self, "patience_min", None)
                            if wait >= (self.patience if pmin is None else min(self.patience, pmin + best_m)):
                                break
                    if verbose and (m % 20 == 0):
                        print(f"  {stage} {m:3d}  train mlogloss {float(_mlogloss_rows(ytr, F).mean()):.4f}"
                              + (f"  val mlogloss {self.val_curve_[-1]:.4f}" if n_val else ""))
                    continue
                if logit:
                    # Newton step: weighted least squares on the clipped working response
                    p = _sigmoid(F)
                    h = np.maximum(p * (1.0 - p), 1e-6)
                    r = np.clip((ytr - p) / h, -self.z_max, self.z_max)
                    self._sw = h if w_tr is None else h * w_tr
                else:
                    r = ytr - F
                if stage == "add":
                    unit = _AddUnit(_solve_pd(A_add, Bc.T @ r / N_tr))
                elif self.subsample < 1.0:
                    rows = self._rng.choice(N_tr, max(2, int(self.subsample * N_tr)), replace=False)
                    Bs = Bc[rows]
                    loss, unit = self._fit_unit(Bs, Xtr[rows], r[rows], Bs.T @ Bs)
                    if unit is None:
                        break
                else:
                    loss, unit = self._fit_unit(Bc, Xtr, r, BtB)
                    if unit is None:
                        break
                self.units_.append(unit)
                fast = self.sparse_gram and getattr(unit, "fast", False)    # projections from the nonzeros
                F += self.learning_rate * (unit.g(self._sp_z(unit.a)) if fast else unit.predict_from_B(Bc))
                if n_val:
                    Fv += self.learning_rate * (unit.g(_kn.inner_z(sp_v[0], sp_v[1], self._sp_mean, unit.a))
                                                if fast else unit.predict_from_B(Bv))
                    v = self._val_value(y[va], Fv, w_va)
                    self.val_curve_.append(v)
                    if v < best_val - 1e-12:
                        best_val, best_m, wait = v, len(self.units_), 0
                        best_F, best_Fv = F.copy(), Fv.copy()
                    else:
                        wait += 1
                        pmin = getattr(self, "patience_min", None)
                        if wait >= (self.patience if pmin is None else min(self.patience, pmin + best_m)):
                            break
                if verbose and (m % 20 == 0):
                    if logit:
                        print(f"  {stage} {m:3d}  train logloss {float(_logloss_rows(ytr, F).mean()):.4f}"
                              + (f"  val logloss {self.val_curve_[-1]:.4f}" if n_val else ""))
                    else:
                        print(f"  {stage} {m:3d}  train mse {float(((ytr - F) ** 2).mean()):.4f}"
                              + (f"  val rmse {self.val_curve_[-1]:.4f}" if n_val else ""))
        if paused:
            self._state = dict(F=F, Fv=Fv, best_F=best_F, best_Fv=best_Fv, units=self.units_,
                               val_curve=self.val_curve_, best_val=best_val, best_m=best_m, wait=wait, m=m,
                               rng=self._rng.bit_generator.state, rng_screen=self._rng_screen.bit_generator.state)
        elif n_val:
            self.units_ = self.units_[:best_m]
        if n_val:
            self._val_sq_ = self._val_rows(y[va], best_Fv, w_va)   # per-row validation loss at the best round
        self._add_cho = None

    def predict(self, X: np.ndarray) -> np.ndarray:
        if getattr(self, "members_", None):
            return np.mean([m.predict(X) for m in self.members_], axis=0)
        Bc = self._inner_design(X)
        if self._multi():
            F = np.tile(self.base_score_, (len(X), 1))
            if getattr(self, "backbone_used_", None) == "fs":
                F = F + self._backbone_predict(X)
            for u in self.units_:
                F[:, u.cls] += self.learning_rate * u.predict_from_B(Bc)
            return F
        F = np.full(len(X), self.base_score_)
        if getattr(self, "backbone_used_", None) == "fs":
            F = F + self._backbone_predict(X)
        for u in self.units_:
            F += self.learning_rate * u.predict_from_B(Bc)
        return F

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """loss='logistic': class probabilities, columns (P(y=0), P(y=1)); loss='multinomial': the softmax of
        the K logits."""
        if self._multi():
            return _softmax(self.predict(X))
        if not self._logistic():
            raise ValueError("predict_proba needs loss='logistic'")
        p1 = _sigmoid(self.predict(X))
        return np.column_stack([1.0 - p1, p1])

    # ── interpretation ───────────────────────

    def inner_function(self, unit: int, p: int, x: np.ndarray) -> np.ndarray:
        s, e = self.blocks_[p], self.blocks_[p + 1]
        B = self.bases_[p](x) - self.col_means_[p]
        return B @ self.units_[unit].a[s:e]

    def outer_function(self, unit: int, z: np.ndarray) -> np.ndarray:
        u = self.units_[unit]
        return u.gbasis(z) @ u.c
