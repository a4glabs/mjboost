"""The C++ kernels: the same results for every number of threads and instruction set, and as the numba version."""
import os
import subprocess
import sys

import numpy as np
import pytest

from mjboost import MJBoostClassifier, MJBoostRegressor, _core, _kernels
from test_mjboost import data

cpp = pytest.mark.skipif(_kernels.backend != "cpp", reason="installed without the C++ kernels")
CODE = """
import sys, numpy as np
from test_kernels import predictions
np.save(sys.argv[1], predictions())
"""


def predictions():
    """Regression, two and three classes with missing values and a categorical input, and a fit on row windows."""
    df, y = data()
    fast = dict(selection="fast", max_units=8, params=dict(backbone="fs", n_knots_bb=16))
    out = [MJBoostRegressor(**fast).fit(df, y).predict(df)]
    for cut in ([0.5], [1 / 3, 2 / 3]):
        out.append(MJBoostClassifier(**fast).fit(df, np.digitize(y, np.quantile(y, cut))).decision_function(df).ravel())
    rng = np.random.default_rng(0)
    X = rng.standard_normal((6000, 5))
    X[:, 4] = rng.integers(0, 4, 6000)
    t = 1e5 * (X[:, 0] * X[:, 1] + np.sin(X[:, 2]) + X[:, 4] * X[:, 3])     # large values: Cholesky can fail
    out.append(MJBoostRegressor(**fast).fit(X, t).predict(X))
    return np.concatenate(out)


@pytest.fixture(scope="module")
def reference():
    return predictions()


@cpp
def test_threads_do_not_change_the_result(monkeypatch):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((7000, 5))
    y = X[:, 0] * X[:, 1] + X[:, 2] + 0.1 * rng.standard_normal(7000)
    seen, unit = [], _kernels.fit_unit

    def spy(*a):
        seen.append(_kernels.threads)
        return unit(*a)
    monkeypatch.setattr(_kernels, "fit_unit", spy)
    # one fit at a time (eval_set): the cores go to the threads of the unit fits
    p = [MJBoostRegressor(selection="fast", max_units=15, n_jobs=n).fit(X[:6000], y[:6000], eval_set=(X[6000:], y[6000:]))
         .predict(X) for n in (1, 2, 4)]
    assert set(seen) == {1, 2, 4} and _kernels.threads == 1
    assert np.array_equal(p[0], p[1]) and np.array_equal(p[0], p[2])


def other(tmp_path, **env):
    f = tmp_path / "p.npy"
    path = os.pathsep.join([os.path.dirname(__file__), os.path.dirname(os.path.dirname(_core.__file__)),
                            os.environ.get("PYTHONPATH", "")])
    subprocess.run([sys.executable, "-c", CODE, str(f)], check=True, env={**os.environ, "PYTHONPATH": path, **env})
    return np.load(f)


@cpp
@pytest.mark.parametrize("isa", ["0", "1"])
def test_instruction_sets_agree(reference, tmp_path, isa):
    assert np.array_equal(other(tmp_path, MJBOOST_ISA=isa), reference)


@cpp
def test_equals_numba(reference, tmp_path):
    pytest.importorskip("numba")
    assert np.array_equal(other(tmp_path, MJBOOST_KERNELS="numba"), reference)


def test_dense_helpers():
    """rows_gram, rows_apply and bspl_rows (options outside the default path) against scipy's design matrix."""
    b = _core._Basis1D(np.linspace(-1, 1, 50), 6)
    x = np.r_[np.random.default_rng(0).uniform(-1.2, 1.2, 200), -1, 1]
    i0, B, dB = b.rows_d(x)
    D, r, c = b(x), np.sin(x), np.random.default_rng(1).standard_normal(b.k)
    G, g = _kernels.rows_gram(i0, B, r, b.k)
    assert np.allclose(np.triu(D.T @ D), G) and np.allclose(D.T @ r, g)
    assert np.allclose(_kernels.rows_apply(i0, B, c), D @ c)
    assert np.allclose(_kernels.rows_apply(i0, dB, c), b.deriv_c(x, c))
