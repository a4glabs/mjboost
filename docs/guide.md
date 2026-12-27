# User guide

## Installation

```bash
pip install mjboost
pip install "mjboost[plot]"                                  # with matplotlib for the figures
pip install git+https://github.com/a4glabs/mjboost           # the current state of the repository
```

Requirements: Python ≥ 3.9, numpy, scipy, pandas, scikit-learn; no GPU. The wheels for Linux (x86-64 and ARM,
glibc ≥ 2.28, which includes Google Colab), macOS 11 or later (Apple silicon and Intel) and Windows (x64) contain the unit
fits compiled from C++, so the first fit starts at once. On other systems pip installs the version that uses numba; there the
first fit in a new environment compiles for some 25 seconds. `mjboost._kernels.backend` tells which one runs (`"cpp"` or
`"numba"`). With a C++17 compiler, `pip install --no-binary mjboost mjboost` builds the C++ version from source. An
installation without the C++ kernels (for example from source, without a compiler) needs numba:
`pip install "mjboost[numba]"`.

## Quick start

```python
import pandas as pd
from mjboost import MJBoostRegressor

model = MJBoostRegressor().fit(X_train, y_train)    # pandas DataFrame or NumPy array
pred = model.predict(X_test)
```

DataFrame columns of type `category`, `object`, `bool` or `string` are categorical (each enters a unit as one
input); numeric columns may contain `NaN`. A level not seen in training gets the reference value of its
input. `cat_features` overrides the detection with a list of column names or positions.

Classification, binary or multiclass:

```python
from mjboost import MJBoostClassifier

clf = MJBoostClassifier().fit(X_train, y_train)     # two or more labels
proba = clf.predict_proba(X_test)                   # columns follow clf.classes_
```

With two classes the model is a logistic boosting of the log-odds (Newton steps). With three or more it is a
softmax boosting: every round adds one unit per class, fitted by a Newton step on the multinomial log-loss.

Both estimators follow the scikit-learn API (`get_params`, `clone`, `Pipeline`, `cross_val_score`, pickling).

A quick first model, on every CPU core:

```python
model = MJBoostRegressor(selection="fast", n_jobs=-1).fit(X_train, y_train)
```

A validation set of your own, row weights, importances, saving:

```python
import mjboost
model = MJBoostRegressor(selection="fast").fit(X_train, y_train, sample_weight=w,
                                               eval_set=[(X_val, y_val)])   # stops early on X_val
model.best_iteration_, model.evals_result_["valid_0"]["rmse"]
model.feature_importances_                 # shares of the output variance, interactions included

model.save_model("model.mjb")              # numbers and JSON, no pickle
model = mjboost.load_model("model.mjb")    # the same predictions, bit for bit
```

- **`eval_set`** takes the place of the inner cross-validation: the candidates are compared and stopped on these rows
  and the model is one fit on all of `X_train`, not an average of five. The rows of `eval_set` are thereby used for
  selection, so the test error needs other rows.
- **`sample_weight`**: only the ratios matter, and a row of weight 0 is left out. The weights enter the loss, not the
  knot positions. `explain()` and `feature_importances_` refer to the unweighted distribution of the training rows.
- **`feature_importances_`** is the Sobol total effect of each input under the training marginals, normalized to sum
  to 1: its main effect and all its interactions, of any order. `explain()` separates main effects and pairs.

## Reading the fitted model

```python
ex = model.explain()                     # exact functional ANOVA (log-odds scale for a binary classifier)
ex = clf.explain(class_="setosa")        # multiclass: the logit of one class

ex.shares(X_test)                        # variance shares of main / pair / higher-order parts, R² of truncations
ex.importance(X_test)                    # spread of every main and pair effect, largest first
ex.main_effect("age")                    # DataFrame: value, effect (one row per level for a categorical input)
xa, xb, F = ex.pair_effect("lat", "long")
C = ex.components(X_test)                # f0, main effects, pair effects, remainder, prediction per row

ex.plot_main("age"); ex.plot_pair("lat", "long"); ex.plot_shares(X_test)
```

The decomposition is taken with respect to the product of the training marginals:
f0 = E f, f_j = E[f | x_j] − f0, f_jk = E[f | x_j, x_k] − f_j − f_k − f0, and the remainder holds the
interactions of order three and higher. At every row the parts sum to the prediction.

## Model selection and options

By default (`selection="two_race"`, the setting of the paper) five-fold cross-validation inside the training
data chooses the additive backbone (on or off), the unit resolution (16 or 32 interior knots), the column
fraction (0.5 or 1) and support pruning (on or off). The candidates are raced on the first inner fold with
stops at 100 and 200 units, and three finalists continue on the other folds. Two races run on the same
folds, one over the eight candidates with support pruning and one over all sixteen; the winner of the second
replaces that of the first when its cross-validated loss is lower. The prediction is the average of the five
fold models. `model.selection_` reports the winning race, its candidate and the inner loss of each race.

`selection="fast"` skips the selection and averages the five fold models of one fixed candidate (no backbone, 16 knots,
all columns, support pruning on). Time to fit and test RMSE on fold 0 of three CTR23 tasks, five processes on a CPU
server, one run each:

| Task (training rows) | `"fast"` | `"two_race"` | `"two_race"` in 0.2.0 |
|---|---|---|---|
| concrete (927) | 2.0 s, 5.20 | 15.3 s, 5.42 | 25.3 s, 5.42 |
| white wine (4,408) | 13.1 s, 0.603 | 79.8 s, 0.559 | 97.4 s, 0.559 |
| California housing (18,576) | 12.2 s, 48,615 | 52.4 s, 45,064 | 108.2 s, 45,064 |

| Parameter | Default | Meaning |
|---|---|---|
| `selection` | `"two_race"` | `"fast"`: one fixed candidate; `"pruned"`: the first race only; `"all"`: the second only |
| `cat_features` | `"auto"` | categorical columns: `"auto"`, `None`, or a list of names / positions |
| `max_units` | 4000 | maximum number of units per fold model (early stopping decides) |
| `learning_rate` | 0.3 | shrinkage of every unit |
| `max_inputs_per_unit` | 12 | cap on the inputs a unit may use |
| `n_jobs` | 1 | CPU cores, `-1` for all: first one process per inner cross-validation fit, then threads inside the unit fits (C++ version). The result does not depend on it |
| `random_state` | 0 | seed of the inner folds and column draws |
| `params` | `None` | dict of further settings of the underlying `KAUnitBoost` (for experts) |

## Reproducibility

Two fits on the same data with the same `random_state` give the same predictions bit for bit, whatever `n_jobs`, the
instruction set, or the kernels (C++ or numba) on a machine. The exception is macOS with numpy on Apple's Accelerate library,
the default of the current numpy wheels there: its matrix products can differ in the last digits from call to call.

Such last digits matter more than one may expect. Boosting picks between nearly equal candidates in every round, so a change of
the input by 1e-15 can move the predictions about as much as another `random_state`: on small test data of 300 rows by 2 to 13%
of their standard deviation, with a test error in the same range. Expect this between repeated fits on macOS, and between
machines or versions of numpy and scipy everywhere. Keep the fitted model (`save_model`) where the exact predictions matter.

## Results

On the 35 regression tasks of OpenML-CTR23 (ten folds, one thread per fit), MJBoost has a lower test RMSE than EBM on
21 tasks, a statistically equal one on 12 and a higher one on 2, with a 29.1% lower geometric-mean RMSE; against tuned
LightGBM it is lower on 10, equal on 13 and higher on 12, with a 13.2% lower geometric mean that a few tasks with
large gains drive (median task +0.9%). On synthetic targets of interaction order three to six its test error is up to
13 times lower than that of EBM. On 32 binary tasks of OpenML-CC18 its test log-loss is on par with that of EBM, and
on the 11 multiclass tasks of CC18 with at most 30 inputs and 5,500 rows (ten folds) its mean log-loss is lower than
that of EBM on 8 and than that of tuned LightGBM on 7 (median ratios -5.1% and -7.8%). Over the CTR23 run MJBoost
(0.1.0, without shared fits) used 130 CPU-hours, EBM 68 and tuned LightGBM 19.
