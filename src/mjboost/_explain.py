"""Exact functional ANOVA of a fitted MJBoost model, in the units of the inputs.

    f(x) = f0 + sum_j f_j(x_j) + sum_{j<k} f_jk(x_j, x_k) + r(x)

with respect to the product of the training marginals: f0 = E f, f_j = E[f | x_j] - f0,
f_jk = E[f | x_j, x_k] - f_j - f_k - f0, and r the interactions of order three and higher. The parts sum to
the prediction at every row (for a classifier: to the log-odds). Because a KA unit depends on each input only
through one inner function, every expectation reduces to one-dimensional convolutions (no sampling).
"""
import numpy as np
import pandas as pd

from ._fanova import KAUDecomposition, summarize


class Explanation:
    """Built by `estimator.explain()`.

    components(X)            f0, main effects (DataFrame), pair effects, remainder and prediction at the rows of X
    shares(X, y=None)        variance shares of the parts and R^2 (and with y the RMSE) of the truncated models
    importance(X)            spread (standard deviation) of every main and pair effect over the rows of X
    main_effect(name)        the curve f_j over the range of the input (levels for a categorical input)
    pair_effect(a, b)        the surface f_ab on a grid of the two inputs
    plot_main / plot_pair / plot_shares   the same as figures (needs matplotlib)
    """

    def __init__(self, estimator, n_grid=2048, n_quant=2000, model=None, label=None):
        self.estimator = estimator
        self.prep = estimator.prep_
        self.names = list(self.prep.model_names_)
        self.label = label            # the class whose logit is explained (multiclass), else None
        self.decomposition = KAUDecomposition(estimator.model_ if model is None else model, None, n_grid=n_grid,
                                              n_quant=n_quant, marg=estimator.marginals_)
        self.f0 = float(self.decomposition.f0)

    # -- helpers ----------------------------------------------------------------------------------------
    def _col(self, name):
        name = str(name)
        if name not in self.names:
            dropped = getattr(self.prep, "dropped_", [])
            why = " (dropped in training: constant or empty)" if name in dropped else ""
            raise KeyError(f"{name!r} is not an input of the model{why}")
        return self.names.index(name)

    def _pair_key(self, a, b):
        j, k = sorted((self._col(a), self._col(b)))
        return j, k

    @property
    def pairs(self):
        """The pairs of inputs that share at least one unit."""
        return [(self.names[j], self.names[k]) for j, k in sorted(self.decomposition.pairs)]

    # -- decomposition at rows ----------------------------------------------------------------------------
    def components(self, X):
        Z = self.prep.transform(X)
        C = self.decomposition.components(Z)
        idx = X.index if isinstance(X, pd.DataFrame) else None
        main = pd.DataFrame(C["main"], columns=self.names, index=idx)
        pair = {(self.names[j], self.names[k]): v for (j, k), v in C["pair"].items()}
        return dict(f0=self.f0, main=main, pair=pair, rest=C["rest"], prediction=C["pred"])

    def shares(self, X, y=None):
        Z = self.prep.transform(X)
        C = self.decomposition.components(Z)
        yy = None
        if y is not None:
            if hasattr(self.estimator, "classes_"):
                raise ValueError("shares(X, y) gives RMSE of truncations for regression only; call shares(X)")
            yy = np.asarray(y, dtype=float).ravel()
        S = summarize(C, yy)
        out = dict(main=S["var_main"], pairs=S["var_pair"], higher_order=S["var_rest"],
                   r2_main=S["r2_main"], r2_main_and_pairs=S["r2_upto2"])
        if yy is not None:
            out.update(rmse_full=S["rmse_full"], rmse_main_and_pairs=S["rmse_upto2"], rmse_main=S["rmse_main"])
        return {k: float(v) for k, v in out.items()}

    def importance(self, X):
        """Standard deviation over the rows of X of every main effect and pair effect, largest first."""
        C = self.components(X)
        rows = [(n, "main", float(C["main"][n].std())) for n in self.names]
        rows += [(f"{a} x {b}", "pair", float(np.std(v))) for (a, b), v in C["pair"].items()]
        rows.append(("order >= 3", "rest", float(np.std(C["rest"]))))
        return pd.DataFrame(rows, columns=["term", "kind", "sd"]).sort_values("sd", ascending=False,
                                                                                ignore_index=True)

    # -- curves and surfaces ------------------------------------------------------------------------------
    def _grid(self, name, n, q):
        """Model values of a grid over input `name` and their raw values."""
        j = self._col(name)
        v, w = self.decomposition.marg[j]
        obs = ~np.isnan(v)
        if name in self.prep.levels_:
            z = v[obs]
        elif obs.sum() <= n:
            z = v[obs]
        else:
            cw = np.cumsum(w[obs]) / w[obs].sum()
            lo, hi = np.interp([q, 1 - q], cw, v[obs])
            z = np.linspace(lo, hi, n)
        return z, self.prep.to_raw(name, z)

    def main_effect(self, name, values=None, n=200, q=0.005):
        """DataFrame (value, effect): f_name over the input's range between the q and 1 - q quantiles of the
        training values (every level for a categorical input; a row for a missing value when training had
        one), or at the given raw `values`."""
        j = self._col(name)
        if values is None:
            z, raw = self._grid(str(name), n, q)
            if self.prep.train_nan_.get(str(name)):
                z, raw = np.r_[z, np.nan], np.r_[raw.astype(object), None]
        else:
            raw = np.asarray(values, dtype=object)
            z = self.prep.to_model(str(name), values)
        f = self.decomposition.main_curve(j, np.asarray(z, dtype=float))
        return pd.DataFrame({"value": raw, "effect": f})

    def pair_effect(self, a, b, n=60, q=0.005):
        """(values of a, values of b, surface): f_ab on a grid, surface[i, l] at (a_i, b_l)."""
        ja, jb = self._col(a), self._col(b)
        za, ra = self._grid(str(a), n, q)
        zb, rb = self._grid(str(b), n, q)
        if ja < jb:
            F = self.decomposition.pair_surface(ja, jb, za, zb)
        else:
            F = self.decomposition.pair_surface(jb, ja, zb, za).T
        return ra, rb, F

    def _scale(self):
        if self.label is not None:
            return f"logit effect ({self.label})"
        return "log-odds effect" if hasattr(self.estimator, "classes_") else "effect"

    # -- figures ------------------------------------------------------------------------------------------
    def plot_main(self, name, ax=None, color="#D55E00", **kw):
        import matplotlib.pyplot as plt
        ax = ax or plt.subplots(figsize=(3.2, 2.4))[1]
        d = self.main_effect(name, **kw)
        d = d[d["value"].notna()]
        if str(name) in self.prep.levels_:
            ax.bar(range(len(d)), d["effect"], color=color)
            ax.set_xticks(range(len(d)), [str(v) for v in d["value"]], rotation=90 if len(d) > 8 else 0)
        else:
            ax.plot(d["value"].astype(float), d["effect"], color=color, lw=1.5)
        ax.axhline(0, color="#999999", lw=0.6, ls=":")
        ax.set_xlabel(str(name))
        ax.set_ylabel(self._scale())
        return ax

    def plot_pair(self, a, b, ax=None, cmap="RdBu_r", levels=15, **kw):
        import matplotlib.pyplot as plt
        ax = ax or plt.subplots(figsize=(3.6, 2.8))[1]
        ra, rb, F = self.pair_effect(a, b, **kw)
        cat_a, cat_b = str(a) in self.prep.levels_, str(b) in self.prep.levels_
        xa = np.arange(len(ra)) if cat_a else ra.astype(float)
        xb = np.arange(len(rb)) if cat_b else rb.astype(float)
        m = float(np.max(np.abs(F))) or 1.0
        cs = ax.contourf(xa, xb, F.T, levels=np.linspace(-m, m, levels), cmap=cmap)
        if cat_a:
            ax.set_xticks(xa, [str(v) for v in ra], rotation=90)
        if cat_b:
            ax.set_yticks(xb, [str(v) for v in rb])
        ax.set_xlabel(str(a)); ax.set_ylabel(str(b))
        ax.figure.colorbar(cs, ax=ax)
        return ax

    def plot_shares(self, X, ax=None):
        import matplotlib.pyplot as plt
        ax = ax or plt.subplots(figsize=(3.2, 1.8))[1]
        s = self.shares(X)
        vals = [s["main"], s["pairs"], s["higher_order"]]
        ax.barh(["Main", "Pairs", "Order >= 3"], vals, color=["#D55E00", "#E69F00", "#56B4E9"])
        ax.invert_yaxis()
        ax.set_xlabel("Variance share of prediction")
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.2f}", va="center")
        return ax
