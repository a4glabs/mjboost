# MJBoost

**Gradient boosting that goes beyond pairwise interactions and still shows you what it learned.**

[![PyPI](https://img.shields.io/pypi/v/mjboost)](https://pypi.org/project/mjboost/)
[![Tests](https://github.com/a4glabs/mjboost/actions/workflows/tests.yml/badge.svg)](https://github.com/a4glabs/mjboost/actions/workflows/tests.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2611.25942-b31b1b)](https://arxiv.org/abs/2611.25942)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/a4glabs/mjboost/blob/main/LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/a4glabs/mjboost/blob/main/examples/mjboost_iris_en.ipynb)

![Left: test error on synthetic targets against the number of interacting inputs, where MJBoost stays below EBM and tuned LightGBM. Right: one fitted model of airfoil noise read as a curve, a surface, and the share of the model that curves and surfaces reproduce.](https://raw.githubusercontent.com/a4glabs/mjboost/main/docs/images/hero.png)

```bash
pip install mjboost
```

```python
from mjboost import MJBoostRegressor

model = MJBoostRegressor(selection="fast", n_jobs=-1).fit(X_train, y_train)   # DataFrame or NumPy array
pred = model.predict(X_test)

ex = model.explain()                    # main effects, pair effects, higher-order remainder
ex.importance(X_test)                   # the largest effects first
ex.plot_main("age")                     # one input: a curve           (pip install "mjboost[plot]")
ex.plot_pair("lat", "long")             # two inputs: a surface
```

New here? Run the [iris notebook in Colab](https://colab.research.google.com/github/a4glabs/mjboost/blob/main/examples/mjboost_iris_en.ipynb). It takes a few minutes and needs no setup.
한국어: [붓꽃 예제](https://colab.research.google.com/github/a4glabs/mjboost/blob/main/examples/mjboost_iris.ipynb), [긴 데모](https://colab.research.google.com/github/a4glabs/mjboost/blob/main/examples/mjboost_colab_demo.ipynb).

## Why MJBoost

Interpretable boosting models such as [EBM](https://github.com/interpretml/interpret) usually stop at pairs of inputs, because
that is what a plot can show. When three or more inputs act together, that part of the signal is lost. Tree ensembles
capture it but need a separate tool to be explained.

MJBoost adds one Kolmogorov–Arnold unit per round, `g(φ₁(x₁) + φ₂(x₂) + …)`, with penalized splines for `g` and every
`φ`. A unit can hold an interaction of any order. Each input enters it through one function only, so the fitted model splits
into main effects, pair effects and a higher-order remainder without sampling, and the parts add up to the prediction.
You see the curves and surfaces, and you see how much they leave out.

- **scikit-learn interface:** regression, binary and multiclass classification; pipelines, cross-validation, pickling
- **Tables as they are:** categorical columns and missing values need no preprocessing
- **Practical:** `eval_set`, `sample_weight`, `feature_importances_`, `save_model` / `load_model`
- **No GPU:** the core is compiled C++, with a numba version that gives the same results

## How it compares

Test error in the [paper](https://arxiv.org/abs/2611.25942), ten folds, LightGBM tuned on a 12-point grid. Win / tie / loss
counts tasks with a significantly lower, statistically equal or significantly higher error of MJBoost.

| Benchmark | against EBM | against tuned LightGBM |
|---|---|---|
| Regression: 35 tasks of OpenML-CTR23 (RMSE) | **21 / 12 / 2** | 10 / 13 / 12 |
| Geometric-mean RMSE on these tasks | **−29.1%** | −13.2% (median task +0.9%) |
| Binary classification: 32 tasks of OpenML-CC18 (log-loss) | on par | 2 / 19 / 11 |

**A good fit** when you would use EBM but suspect interactions of three or more inputs, when the target is smooth, or when
you need to read the model. **Use something else** when only speed counts: over the regression benchmark MJBoost took 130
CPU-hours, EBM 68 and tuned LightGBM 19 (version 0.1.0; later versions are faster).

<details>
<summary>All 35 regression tasks</summary>

![Test RMSE of MJBoost relative to EBM and to tuned LightGBM on each of the 35 tasks of OpenML-CTR23](https://raw.githubusercontent.com/a4glabs/mjboost/main/docs/images/ctr23.png)

Points left of the line: MJBoost has the lower error. Filled: significant at 5%. Whiskers: 95% intervals over ten folds.
† tasks used during development.
</details>

## How it works

![MJBoost on airfoil self-noise: five inputs, two fitted Kolmogorov-Arnold units, the boosted prediction, and the functional ANOVA of the fitted model](https://raw.githubusercontent.com/a4glabs/mjboost/main/docs/images/overview.png)

Units are fitted by alternating closed-form least-squares steps, started from principal Hessian directions of the residual;
an additive spline backbone carries the main effects. The [paper](https://arxiv.org/abs/2611.25942) has the details.

## Documentation

- [User guide](https://github.com/a4glabs/mjboost/blob/main/docs/guide.md): classification, explanations, model selection, all parameters
- [Examples](https://github.com/a4glabs/mjboost/tree/main/examples)
- [Changelog](https://github.com/a4glabs/mjboost/blob/main/CHANGELOG.md)
- [Project page](https://a4glabs.github.io/mjboost.html)

**Platforms:** Python ≥ 3.9. pip installs compiled C++ kernels on Linux (x86-64 and ARM, glibc ≥ 2.28, Google Colab included),
macOS 11 or later (Apple silicon and Intel) and Windows (x64). Elsewhere it installs a version that needs
[numba](https://numba.pydata.org) and compiles for some 25 seconds at the first fit.

Questions, bugs and data sets where MJBoost does badly are all welcome in the
[issues](https://github.com/a4glabs/mjboost/issues). See [CONTRIBUTING.md](https://github.com/a4glabs/mjboost/blob/main/CONTRIBUTING.md) to work on the code.

## Citation

```bibtex
@misc{cheon2026mjboost,
  title         = {Gradient Boosting with Kolmogorov--Arnold Units for Interpretable Regression beyond Pairwise Interactions},
  author        = {Cheon, Minjong and Joo, Hanseon and Lee, Eunji},
  year          = {2026},
  eprint        = {2611.25942},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG}
}
```

## License

[MIT](https://github.com/a4glabs/mjboost/blob/main/LICENSE)
