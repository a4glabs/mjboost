"""scikit-learn estimators of MJBoost with the setting of the paper.

Model selection (selection="two_race", the default): five-fold cross-validation inside the training data
chooses the backbone (on or off), the unit resolution (16 or 32 interior knots), the column fraction (0.5 or 1)
and support pruning (on or off). The candidates are raced: all run on the first inner fold, a candidate is
stopped at 100 and 200 units when its validation errors exceed the leader's by more than two standard errors
of the paired difference, and three finalists continue on the other folds. Two races run on the same folds,
one over the eight candidates with pruning and one over all sixteen; the winner of the second replaces that
of the first when its cross-validated loss is strictly lower. The prediction is the average of the five
fold models of the chosen candidate.
selection="pruned" runs the first race only, selection="all" the second only. The fits that both races need
are made once (since 0.3.0; the result is the same).
selection="fast" does no selection: one fixed candidate, the average of its five fold models.
With eval_set the candidates are fit on all training rows and compared and stopped early on the given rows, and
the model is the one fit of the chosen candidate.
"""
import copy
import time
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from ._core import KAUnitBoost
from ._fanova import marginals, total_effects
from ._prep import TabularPrep

# the setting of the paper (TXRM12 / TXRM12P); only cv_grid differs between the two races
SETTING = dict(learning_rate=0.3, lam_in=0.1, prune_tol=0.15, n_rounds=4000, discrete_knots=True,
               backbone="auto", n_knots_bb="auto", cv_folds=5, patience=50, cv_average=True, cv_race=3,
               sparse_gram=True, fast_bb=True, n_als=3, cv_rungs=[[100, 2], [200, 2]], cv_race_z=2,
               screen_frac=0.15, screen_min=1000, bb_basis_max=1100, rank_pruned=True, refit_top=1, m_max=12)
_RES = [(16, 1.0), (32, 1.0), (16, 0.5), (32, 0.5)]
GRIDS = {
    "pruned": [dict(n_knots_in=k, n_knots_out=k, colsample=c) for k, c in _RES],
    "all": [dict(n_knots_in=k, n_knots_out=k, colsample=c, prune_tol=t) for t in (0.15, 0.0) for k, c in _RES],
}
# selection="fast": the one of the eight candidates with pruning that has the lowest geometric-mean inner CV loss
# over 15 tasks of OpenML-CTR23 (training rows of fold 0; dev/speed_probe/fastpick.py)
GRIDS["fast"] = [dict(n_knots_in=16, n_knots_out=16, colsample=1.0)]
FAST_SETTING = dict(backbone=None, cv_race=0, cv_rungs=None, cv_race_z=None)
RACES = {"two_race": ("pruned", "all"), "pruned": ("pruned",), "all": ("all",), "fast": ("fast",)}


def inner_loss(model):
    """Cross-validated inner loss (training rows only) of the candidate a race picked: RMSE for
    regression, log-loss for classification."""
    info = model.info_
    want = ",".join(f"{k}={v}" for k, v in sorted(info["grid_pick"].items()))
    for key, v in info["val_by_cand"].items():
        head, tail = key.split("|", 1)
        if tail == want and head == str(info["bb_pick"]):
            return float(v)
    raise KeyError(f"{info['bb_pick']}|{want} not among the finalists")


_METRIC = {"squared": "rmse", "logistic": "binary_logloss", "multinomial": "multi_logloss"}


def _weights(w, n, what):
    """Checked row weights as a float array, or None."""
    if w is None:
        return None
    w = np.asarray(w, dtype=float).ravel()
    if len(w) != n:
        raise ValueError(f"{what} has {len(w)} values for {n} rows")
    if not np.all(np.isfinite(w)) or np.any(w < 0) or not np.any(w > 0):
        raise ValueError(f"{what} must be finite, not negative and not all zero")
    return w


def _positive(X, y, w, what):
    """(X, y, w) without the rows of weight zero; w is None when all weights are equal."""
    n = len(y)
    if hasattr(X, "shape") and X.shape[0] != n or not hasattr(X, "shape") and len(X) != n:
        raise ValueError(f"X has {len(X)} rows and y has {n}")
    w = _weights(w, n, what)
    if w is None:
        return X, y, None
    keep = w > 0
    if not keep.all():
        X = X[keep] if isinstance(X, (pd.DataFrame, pd.Series)) else np.asarray(X)[keep]
        y, w = y[keep], w[keep]
    return X, y, None if np.all(w == w[0]) else w


def _one_eval_set(eval_set):
    """(X, y) from eval_set=(X, y) or eval_set=[(X, y)]."""
    if isinstance(eval_set, list):
        if len(eval_set) != 1:
            raise ValueError("eval_set takes one validation set: (X_val, y_val) or [(X_val, y_val)]")
        eval_set = eval_set[0]
    if not isinstance(eval_set, (tuple, list)) or len(eval_set) != 2:
        raise ValueError("eval_set must be (X_val, y_val) or [(X_val, y_val)]")
    return eval_set


class _MJBoostBase(BaseEstimator):
    def __init__(self, selection="two_race", cat_features="auto", max_units=4000, learning_rate=0.3,
                 max_inputs_per_unit=12, n_jobs=1, random_state=0, verbose=False, params=None):
        self.selection = selection
        self.cat_features = cat_features
        self.max_units = max_units
        self.learning_rate = learning_rate
        self.max_inputs_per_unit = max_inputs_per_unit
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.verbose = verbose
        self.params = params

    def _config(self, loss):
        cfg = dict(copy.deepcopy(SETTING), n_rounds=int(self.max_units), learning_rate=float(self.learning_rate),
                   m_max=self.max_inputs_per_unit, n_jobs=self.n_jobs, random_state=self.random_state,
                   loss=loss)
        if self.selection == "fast":
            cfg.update(copy.deepcopy(FAST_SETTING))
        cfg.update(self.params or {})
        return cfg

    def _fit(self, X, y, loss, w=None, valid=None):
        """y, w and valid = (X, y, w) of the validation rows are encoded and checked by the callers."""
        if self.selection not in RACES:
            raise ValueError(f"selection must be one of {sorted(RACES)}, got {self.selection!r}")
        prep = TabularPrep(self.cat_features)
        Z = prep.fit_transform(X)
        if len(y) != len(Z):
            raise ValueError(f"X has {len(Z)} rows and y has {len(y)}")
        if not np.all(np.isfinite(np.asarray(y, dtype=float))):
            raise ValueError("y contains NaN or infinite values")
        Za, ya, wa, splits = Z, y, w, None
        if valid is not None:
            Xv, yv, wv = valid
            Zv = prep.transform(Xv)
            if len(yv) != len(Zv) or len(yv) == 0:
                raise ValueError(f"eval_set has {len(Zv)} rows of X and {len(yv)} of y")
            if not np.all(np.isfinite(np.asarray(yv, dtype=float))):
                raise ValueError("the y of eval_set contains NaN or infinite values")
            Za, ya = np.ascontiguousarray(np.vstack([Z, Zv])), np.concatenate([y, yv])
            if w is not None or wv is not None:
                wa = np.concatenate([np.ones(len(a)) if b is None else b / b.mean() for a, b in ((y, w), (yv, wv))])
            splits = [(np.arange(len(Z)), np.arange(len(Z), len(Za)))]
        cfg = self._config(loss)
        races = RACES[self.selection]
        names = sorted({k for race in races for g in GRIDS[race] for k in g})
        memo = dict(names=names, fits={}, bb={}) if len(races) > 1 else None      # fits shared by the races
        fits = {}
        for race in races:
            c0, t0 = time.process_time(), time.time()
            m = KAUnitBoost(**dict(cfg, cv_grid=copy.deepcopy(GRIDS[race]), cat_features=list(prep.cat_idx_))).fit(
                Za, ya, verbose=bool(self.verbose), sample_weight=wa, splits=splits, memo=memo)
            fits[race] = dict(model=m, inner_loss=inner_loss(m), cpu=time.process_time() - c0,
                              seconds=time.time() - t0)
        pick = races[0]
        for race in races[1:]:
            if fits[race]["inner_loss"] < fits[pick]["inner_loss"]:      # strictly lower; ties keep the first
                pick = race
        self.prep_ = prep
        self.model_ = fits[pick]["model"]
        self.selection_ = dict(race=pick, candidate=dict(backbone=self.model_.info_["bb_pick"] == "fs",
                                                         **self.model_.info_["grid_pick"]),
                               inner_loss={r: f["inner_loss"] for r, f in fits.items()},
                               cpu_seconds={r: f["cpu"] for r, f in fits.items()},
                               wall_seconds={r: f["seconds"] for r, f in fits.items()})
        self.marginals_ = marginals(Z)
        self.feature_names_in_ = np.array(prep.feature_names_in_, dtype=object)
        self.n_features_in_ = len(prep.feature_names_in_)
        self.n_units_ = len(self.model_.units_)
        self.best_iteration_, self.evals_result_, self._importances = None, {}, None
        if valid is not None:
            curve = [float(v) for v in self.model_.val_curve_]           # entry 0: before the first round
            self.best_iteration_ = int(np.argmin(curve))
            self.evals_result_ = {"valid_0": {_METRIC[loss]: curve[1:]}}
        return self

    @property
    def feature_importances_(self):
        """Share of every input column in the output variance, summing to 1 (0 for a column dropped in training):
        the Sobol total effect of the input under the training marginals, which counts its main effect and all
        its interactions, normalized over the inputs. Computed at the first access. Interactions count once for
        each of their inputs; explain() separates main effects and pairs."""
        check_is_fitted(self, "model_")
        if getattr(self, "_importances", None) is None:
            T = total_effects(self.model_, self.marginals_)
            by = dict(zip(self.prep_.model_names_, T / T.sum() if T.sum() > 0 else T))
            self._importances = np.array([by.get(c, 0.0) for c in self.prep_.feature_names_in_])
        return self._importances.copy()

    def save_model(self, path):
        """Write the fitted model to one file (numbers and JSON, no pickle). Read it with mjboost.load_model."""
        check_is_fitted(self, "model_")
        from ._io import save_model
        save_model(self, path)
        return self

    def _raw(self, X):
        check_is_fitted(self, "model_")
        return self.model_.predict(self.prep_.transform(X))

    def explain(self, class_=None):
        """Exact functional ANOVA of the fitted model (see mjboost.Explanation). For a classifier with three or
        more classes, `class_` (one of classes_) picks the class whose logit is decomposed."""
        check_is_fitted(self, "model_")
        from ._explain import Explanation
        if getattr(self.model_, "loss", None) == "multinomial":
            if class_ is None:
                raise ValueError(f"explain(class_=...) needs one of the classes {list(self.classes_)}")
            hit = np.flatnonzero(self.classes_ == class_)
            if len(hit) != 1:
                raise ValueError(f"class_ {class_!r} is not one of {list(self.classes_)}")
            from ._fanova import class_view
            return Explanation(self, model=class_view(self.model_, int(hit[0])), label=class_)
        if class_ is not None and hasattr(self, "classes_") and class_ != self.classes_[1]:
            raise ValueError(f"a binary model explains the log-odds of classes_[1] = {self.classes_[1]!r}")
        return Explanation(self)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    def _more_tags(self):
        return {"allow_nan": True}


class MJBoostRegressor(RegressorMixin, _MJBoostBase):
    """Gradient boosting with Kolmogorov-Arnold units for regression (squared loss).

    Parameters
    ----------
    selection : "two_race" (default, the setting of the paper), "fast" (no selection, one fixed candidate),
        "pruned" (support pruning always on) or "all" (one race over all sixteen candidates)
    cat_features : "auto" (pandas category / object / bool / string columns), None, or a list of column
        names or positions; a categorical column enters a unit as one input
    max_units : maximum number of KA units per fold model (early stopping decides the number)
    learning_rate : shrinkage of every unit
    max_inputs_per_unit : cap on the inputs a unit may use (no effect with at most this many inputs)
    n_jobs : processes for the inner cross-validation fits, -1 for every core (the result does not depend on it)
    random_state : seed of the inner folds and the column draws
    verbose : print the progress of the fits
    params : dict of further KAUnitBoost settings that override the paper's (for experts)

    Attributes
    ----------
    model_ : the fitted KAUnitBoost (the average of five fold models)
    selection_ : which race won, its candidate, the inner loss of each race and the CPU time
    n_units_ : number of KA units over the five fold models
    feature_importances_ : share of every input in the output variance, interactions included
    best_iteration_, evals_result_ : number of rounds kept and the validation curve (with eval_set)
    """

    def fit(self, X, y, sample_weight=None, eval_set=None, eval_sample_weight=None):
        """sample_weight : row weights, not negative; only their ratios matter.
        eval_set : (X_val, y_val) or [(X_val, y_val)], rows that choose the candidate and stop the boosting in
            place of the inner cross-validation; the model is then one fit on all of X.
        eval_sample_weight : row weights of eval_set."""
        X, y, w = _positive(X, np.asarray(y, dtype=float).ravel(), sample_weight, "sample_weight")
        valid = None
        if eval_set is not None:
            Xv, yv = _one_eval_set(eval_set)
            valid = _positive(Xv, np.asarray(yv, dtype=float).ravel(), eval_sample_weight, "eval_sample_weight")
        return self._fit(X, y, "squared", w, valid)

    def predict(self, X):
        return self._raw(X)


class MJBoostClassifier(ClassifierMixin, _MJBoostBase):
    """Gradient boosting with Kolmogorov-Arnold units for classification. Two classes: logistic loss with Newton
    steps, explanations on the log-odds scale of classes_[1]. Three or more classes: softmax (multinomial) loss,
    one unit per class and round, explanations per class on that class's logit (explain(class_=...)).
    Parameters as for MJBoostRegressor."""

    def fit(self, X, y, sample_weight=None, eval_set=None, eval_sample_weight=None):
        """See MJBoostRegressor.fit; the labels of eval_set must occur in y."""
        X, y, w = _positive(X, np.asarray(y).ravel(), sample_weight, "sample_weight")
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("y has a single class")
        two = len(self.classes_) == 2

        def code(v):
            if two:
                return (v == self.classes_[1]).astype(float)
            return np.searchsorted(self.classes_, v).astype(np.int64)
        valid = None
        if eval_set is not None:
            Xv, yv = _one_eval_set(eval_set)
            Xv, yv, wv = _positive(Xv, np.asarray(yv).ravel(), eval_sample_weight, "eval_sample_weight")
            if not np.all(np.isin(yv, self.classes_)):
                raise ValueError("eval_set has labels that do not occur in y")
            valid = (Xv, code(yv), wv)
        return self._fit(X, code(y), "logistic" if two else "multinomial", w, valid)

    def decision_function(self, X):
        """Two classes: log-odds of classes_[1]. Three or more: the logits, one column per class."""
        return self._raw(X)

    def predict_proba(self, X):
        check_is_fitted(self, "model_")
        return self.model_.predict_proba(self.prep_.transform(X))

    def predict(self, X):
        P = self.predict_proba(X)
        if P.shape[1] == 2:
            return self.classes_[(P[:, 1] > 0.5).astype(int)]
        return self.classes_[np.argmax(P, axis=1)]
