"""Added in 0.3.0: shared fits of the two races, n_jobs=-1, selection="fast", eval_set, sample_weight,
feature_importances_, save_model / load_model."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

import mjboost
from mjboost import MJBoostClassifier, MJBoostRegressor
from test_mjboost import FAST, data


@pytest.fixture(scope="module")
def reg():
    df, y = data()
    return df.iloc[:300], y[:300], df.iloc[300:], y[300:]


@pytest.fixture(scope="module")
def three():
    df, y = data()
    lab = np.array(["low", "mid", "high"])[np.digitize(y, np.quantile(y, [1 / 3, 2 / 3]))]
    return df.iloc[:300], lab[:300], df.iloc[300:], lab[300:]


@pytest.fixture(scope="module")
def fast_reg(reg):
    return MJBoostRegressor(selection="fast", **FAST).fit(reg[0], reg[1])


def test_races_share_fits_without_changing_the_result(reg):
    Xa, ya, Xb, _ = reg
    both = MJBoostRegressor(max_units=250).fit(Xa, ya)
    alone = {r: MJBoostRegressor(selection=r, max_units=250).fit(Xa, ya) for r in ("pruned", "all")}
    for r, m in alone.items():
        assert both.selection_["inner_loss"][r] == m.selection_["inner_loss"][r]
    assert np.array_equal(both.predict(Xb), alone[both.selection_["race"]].predict(Xb))


def test_n_jobs_minus_one_runs_in_parallel(reg, monkeypatch, fast_reg):
    asked = []

    class Recorder(joblib.Parallel):
        def __init__(self, n_jobs=None, **kw):
            asked.append(n_jobs)
            super().__init__(n_jobs=1)
    monkeypatch.setattr(joblib, "Parallel", Recorder)
    monkeypatch.setattr(joblib, "effective_n_jobs", lambda n: 4 if n == -1 else (n or 1))
    m = MJBoostRegressor(selection="fast", n_jobs=-1, **FAST).fit(reg[0], reg[1])
    assert asked and max(asked) == 4
    assert np.array_equal(m.predict(reg[2]), fast_reg.predict(reg[2]))


def test_fast(reg, fast_reg):
    p = fast_reg.predict(reg[2])
    assert np.sqrt(np.mean((p - reg[3]) ** 2)) < 0.5 * reg[3].std()
    assert fast_reg.selection_["race"] == "fast" and fast_reg.best_iteration_ is None


def test_eval_set_regression(reg):
    Xa, ya, Xb, yb = reg
    m = MJBoostRegressor(selection="fast", **FAST).fit(Xa, ya, eval_set=[(Xb, yb)])
    curve = m.evals_result_["valid_0"]["rmse"]
    rmse = np.sqrt(np.mean((m.predict(Xb) - yb) ** 2))
    assert m.best_iteration_ == m.n_units_ > 0
    assert np.isclose(curve[m.best_iteration_ - 1], rmse) and np.isclose(min(curve), rmse)
    d = MJBoostRegressor(**FAST).fit(Xa, ya, eval_set=(Xb, yb))
    assert set(d.selection_["inner_loss"]) == {"pruned", "all"} and len(d.model_.members_) == 1
    assert np.isclose(min(d.evals_result_["valid_0"]["rmse"]), np.sqrt(np.mean((d.predict(Xb) - yb) ** 2)))
    with pytest.raises(ValueError):
        MJBoostRegressor(**FAST).fit(Xa, ya, eval_set=[(Xb, yb), (Xb, yb)])


def test_eval_set_classification(three):
    Xa, la, Xb, lb = three
    m = MJBoostClassifier(selection="fast", **FAST).fit(Xa, la, eval_set=(Xb, lb))
    ll = -np.mean(np.log(m.predict_proba(Xb)[np.arange(len(lb)), np.searchsorted(m.classes_, lb)]))
    assert np.isclose(min(m.evals_result_["valid_0"]["multi_logloss"]), ll)
    assert m.n_units_ == 3 * m.best_iteration_
    two, tb = np.where(la == "low", 0, 1), np.where(lb == "low", 0, 1)
    b = MJBoostClassifier(selection="fast", **FAST).fit(Xa, two, eval_set=(Xb, tb))
    p = b.predict_proba(Xb)[np.arange(len(tb)), tb]
    assert np.isclose(min(b.evals_result_["valid_0"]["binary_logloss"]), -np.mean(np.log(p)))
    with pytest.raises(ValueError):
        MJBoostClassifier(selection="fast").fit(Xa, la, eval_set=(Xb, np.repeat("new", len(lb))))


@pytest.mark.parametrize("backbone", [None, "fs"])
@pytest.mark.parametrize("task", ["reg", "two", "three"])
def test_sample_weight(reg, three, task, backbone):
    Xa, _, Xb, _ = reg
    ya = {"reg": reg[1], "two": (three[1] == "low").astype(int), "three": three[1]}[task]
    Est = MJBoostRegressor if task == "reg" else MJBoostClassifier
    raw = (lambda m: m.predict(Xb)) if task == "reg" else (lambda m: m.predict_proba(Xb))
    par = dict(backbone=backbone, n_knots_bb=16)
    fit = lambda X, y, **k: Est(selection="fast", max_units=15, params=par).fit(X, y, **k)
    plain, w = fit(Xa, ya), np.random.default_rng(1).uniform(0.2, 3, len(ya))
    assert np.array_equal(raw(fit(Xa, ya, sample_weight=np.full(len(ya), 2.5))), raw(plain))    # equal weights
    mw = fit(Xa, ya, sample_weight=w)
    assert not np.allclose(raw(mw), raw(plain))
    assert np.array_equal(raw(fit(Xa, ya, sample_weight=4 * w)), raw(mw))                       # only ratios matter
    z = np.r_[np.zeros(40), np.ones(len(ya) - 40)]                                              # zero: row removed
    assert np.array_equal(raw(fit(Xa, ya, sample_weight=z)), raw(fit(Xa.iloc[40:], ya[40:])))


def test_sample_weight_moves_the_fit_to_the_heavy_rows():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (600, 2))
    g, t = np.arange(600) % 2, X[:, 0] * X[:, 1]
    y = np.where(g == 0, 1.0, -1.0) * t + 0.05 * rng.standard_normal(600)
    slope = [np.polyfit(t, MJBoostRegressor(selection="fast", **FAST).fit(X, y, sample_weight=w).predict(X), 1)[0]
             for w in (np.where(g == 0, 20.0, 1.0), np.where(g == 0, 1.0, 20.0), None)]
    assert slope[0] > 0.6 and slope[1] < -0.6 and abs(slope[2]) < 0.3


@pytest.mark.parametrize("loss", ["squared", "logistic"])
def test_integer_weights_match_repeated_rows(loss):
    """Same number of units, no early stopping: the weighted training loss of the weighted fit is that of the fit
    on repeated rows (knots and centering differ slightly), clearly below that of the unweighted fit."""
    from mjboost._core import KAUnitBoost, _logloss_rows
    ratio = []
    for seed in range(4):
        rng = np.random.default_rng(seed)
        X, w = rng.choice(np.linspace(-1, 1, 20), (400, 3)), rng.choice([1, 6], 400)
        f = np.where(w == 6, 1.5, -0.5) * (X[:, 0] * X[:, 1] + X[:, 2] ** 2)
        y = f + 0.1 * rng.standard_normal(400) if loss == "squared" else (rng.random(400) < 1 / (1 + np.exp(-4 * f))) * 1.0
        rep = np.repeat(np.arange(400), w)

        def weighted_loss(Xa, ya, sw=None):
            m = KAUnitBoost(loss=loss, n_rounds=10, learning_rate=0.3, lam_in=0.1, n_knots_in=16, n_knots_out=16,
                            n_als=3, val_frac=0.0, sparse_gram=True, discrete_knots=True).fit(Xa, ya, sample_weight=sw)
            F = m.predict(X)
            return np.average((y - F) ** 2 if loss == "squared" else _logloss_rows(y, F), weights=w)
        ref = weighted_loss(X[rep], y[rep])
        ratio.append([weighted_loss(X, y, w) / ref, weighted_loss(X, y) / ref])
    r = np.exp(np.log(ratio).mean(axis=0))
    assert abs(r[0] - 1) < 0.08 and r[1] > 1.15


def test_bad_weights(reg):
    for w in (np.ones(3), -np.ones(300), np.zeros(300), np.full(300, np.nan)):
        with pytest.raises(ValueError):
            MJBoostRegressor(selection="fast").fit(reg[0], reg[1], sample_weight=w)


def test_feature_importances(fast_reg):
    v = fast_reg.feature_importances_
    assert v.shape == (5,) and np.isclose(v.sum(), 1) and np.all(v >= 0)
    assert v[4] == 0                                   # the constant column
    assert v[0] > v[1] and v[2] > v[3] > 0


def test_feature_importances_see_a_pure_interaction():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (800, 4))
    m = MJBoostRegressor(selection="fast", max_units=150).fit(X, X[:, 0] * X[:, 1])
    v = m.feature_importances_
    assert np.allclose(v[:2], 0.5, atol=0.05)


def test_save_and_load(tmp_path, reg, three, fast_reg):
    Xb = reg[2]
    f = tmp_path / "model.mjb"
    fast_reg.save_model(f)
    m = mjboost.load_model(f)
    assert np.array_equal(m.predict(Xb), fast_reg.predict(Xb))
    assert np.array_equal(m.predict(Xb.to_numpy(dtype=object)), fast_reg.predict(Xb))
    assert np.array_equal(m.feature_importances_, fast_reg.feature_importances_)
    a, b = m.explain().main_effect("city"), fast_reg.explain().main_effect("city")
    pd.testing.assert_frame_equal(a, b)
    assert m.get_params() == fast_reg.get_params()
    c = MJBoostClassifier(selection="fast", max_units=20).fit(three[0], three[1])
    c.save_model(f)
    c2 = mjboost.load_model(f)
    assert np.array_equal(c2.predict_proba(Xb), c.predict_proba(Xb)) and np.array_equal(c2.predict(Xb), c.predict(Xb))
    assert np.array_equal(c2.explain(class_="mid").importance(Xb)["sd"], c.explain(class_="mid").importance(Xb)["sd"])
    m.fit(reg[0], reg[1])                              # a loaded model can be fit again
    assert np.array_equal(m.predict(Xb), fast_reg.predict(Xb))


def test_load_rejects_other_files(tmp_path):
    p = tmp_path / "x.npz"
    np.savez(p, a=np.arange(3))
    with pytest.raises(ValueError):
        mjboost.load_model(p)
    np.savez(p, header=np.frombuffer(json.dumps(dict(format=99, objects=[], root=None)).encode(), np.uint8),
             data=np.zeros(0, np.uint8))
    with pytest.raises(ValueError):
        mjboost.load_model(p)
