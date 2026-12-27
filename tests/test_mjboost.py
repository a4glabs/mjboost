import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from mjboost import MJBoostClassifier, MJBoostRegressor


def uses_accelerate():
    """numpy on Apple's Accelerate: its products can differ in the last digits from call to call."""
    try:
        return "accelerate" in np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"].lower()
    except (TypeError, KeyError):           # numpy < 1.25
        return False


def same(a, b):
    """Two fits agree: bit for bit, or, where the BLAS itself is not reproducible (Accelerate), up to about twice the
    change that rounding-sized noise in the input or another random_state makes on this data (0.17 standard deviations)."""
    a, b = np.asarray(a), np.asarray(b)
    if np.array_equal(a, b) or not uses_accelerate():
        return np.array_equal(a, b)
    return a.shape == b.shape and np.sqrt(np.mean((a - b) ** 2)) < 0.3 * (b.std() if b.size > 1 else abs(b))

FAST = dict(max_units=60)          # few units: the tests check behavior, not accuracy


def data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"a": rng.uniform(-1, 1, n), "b": rng.uniform(-1, 1, n), "c": rng.uniform(-1, 1, n),
                       "city": rng.choice(["x", "y", "z"], n), "const": 1.0})
    df.loc[rng.random(n) < 0.05, "b"] = np.nan
    y = (np.exp(df.a + df.c) * (1 + 0.5 * (df.city == "y")) + np.nan_to_num(df.b) * df.a
         + 0.1 * rng.standard_normal(n)).to_numpy()
    return df, y


@pytest.fixture(scope="module")
def fitted():
    df, y = data()
    m = MJBoostRegressor(**FAST).fit(df.iloc[:300], y[:300])
    return m, df.iloc[300:], y[300:]


def test_fit_predict(fitted):
    m, X, y = fitted
    p = m.predict(X)
    assert p.shape == (len(X),) and np.all(np.isfinite(p))
    assert np.sqrt(np.mean((p - y) ** 2)) < 0.5 * y.std()
    assert m.selection_["race"] in ("pruned", "all")
    assert m.prep_.dropped_ == ["const"]
    assert m.prep_.cat_names_ == ["city"]


def test_array_input_matches_frame(fitted):
    m, X, _ = fitted
    assert np.array_equal(m.predict(X.to_numpy(dtype=object)), m.predict(X))


def test_unseen_level_and_missing(fitted):
    m, X, _ = fitted
    X2 = X.copy()
    X2.loc[X2.index[:2], "city"] = "unseen"
    X2.loc[X2.index[2:4], "city"] = np.nan
    X2.loc[X2.index[4:6], "a"] = np.nan
    assert np.all(np.isfinite(m.predict(X2)))


def test_decomposition_sums_to_prediction(fitted):
    m, X, y = fitted
    ex = m.explain()
    C = ex.components(X)
    total = C["f0"] + C["main"].sum(axis=1).to_numpy() + sum(C["pair"].values(), 0) + C["rest"]
    assert np.max(np.abs(total - m.predict(X))) < 1e-8
    s = ex.shares(X, y)
    assert 0 <= s["r2_main_and_pairs"] <= 1 and s["rmse_full"] > 0
    assert set(ex.main_effect("city")["value"]) == {"x", "y", "z"}
    ra, rb, F = ex.pair_effect("a", "c", n=9)
    assert F.shape == (len(ra), len(rb))
    ra2, rb2, F2 = ex.pair_effect("c", "a", n=9)
    assert np.allclose(F2, F.T)
    assert list(ex.importance(X).columns) == ["term", "kind", "sd"]


def test_pickle_roundtrip(fitted):
    m, X, _ = fitted
    m2 = pickle.loads(pickle.dumps(m))
    assert np.array_equal(m2.predict(X), m.predict(X))


def test_sklearn_clone_and_params():
    m = MJBoostRegressor(selection="pruned", max_units=10)
    c = clone(m)
    assert c.get_params()["selection"] == "pruned" and c.get_params()["max_units"] == 10


def test_bad_selection():
    df, y = data(60)
    with pytest.raises(ValueError):
        MJBoostRegressor(selection="nope").fit(df, y)


def test_classifier_labels_and_proba():
    df, y = data()
    lab = np.where(y > np.median(y), "high", "low")
    m = MJBoostClassifier(selection="pruned", **FAST).fit(df.iloc[:300], lab[:300])
    P = m.predict_proba(df.iloc[300:])
    assert P.shape == (100, 2) and np.allclose(P.sum(axis=1), 1)
    assert set(m.predict(df.iloc[300:])) <= {"high", "low"}
    assert np.mean(m.predict(df.iloc[300:]) == lab[300:]) > 0.7
    with pytest.raises(ValueError):
        MJBoostClassifier().fit(df, np.zeros(len(df)))          # a single class


@pytest.fixture(scope="module")
def multiclass():
    df, _ = data()
    s = (df.a * df.c + 0.5 * (df.city == "y") + np.nan_to_num(df.b)).to_numpy()
    lab = np.array(["low", "mid", "high"])[np.digitize(s, np.quantile(s, [1 / 3, 2 / 3]))]
    m = MJBoostClassifier(selection="pruned", **FAST).fit(df.iloc[:300], lab[:300])
    return m, df.iloc[300:], lab[300:]


def test_multiclass_proba_and_labels(multiclass):
    m, X, lab = multiclass
    assert list(m.classes_) == ["high", "low", "mid"]
    P = m.predict_proba(X)
    assert P.shape == (len(X), 3) and np.allclose(P.sum(axis=1), 1)
    assert m.decision_function(X).shape == (len(X), 3)
    assert np.array_equal(m.predict(X), m.classes_[P.argmax(axis=1)])
    assert np.mean(m.predict(X) == lab) > 0.6


def test_multiclass_decomposition_per_class(multiclass):
    m, X, _ = multiclass
    L = m.decision_function(X)
    for k, c in enumerate(m.classes_):
        C = m.explain(class_=c).components(X)
        total = C["f0"] + C["main"].sum(axis=1).to_numpy() + sum(C["pair"].values(), 0) + C["rest"]
        assert np.max(np.abs(total - L[:, k])) < 1e-8
    assert set(m.explain(class_="mid").main_effect("city")["value"]) == {"x", "y", "z"}
    with pytest.raises(ValueError):
        m.explain()
    with pytest.raises(ValueError):
        m.explain(class_="none of them")


def test_multiclass_pickle(multiclass):
    m, X, _ = multiclass
    assert np.array_equal(pickle.loads(pickle.dumps(m)).predict_proba(X), m.predict_proba(X))
