"""MJBoost on two data sets bundled with scikit-learn (no download)."""
import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split

from mjboost import MJBoostClassifier, MJBoostRegressor

# regression
X, y = load_diabetes(return_X_y=True, as_frame=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
reg = MJBoostRegressor().fit(Xtr, ytr)
print("diabetes test RMSE:", np.sqrt(np.mean((reg.predict(Xte) - yte) ** 2)))
print("selection:", reg.selection_["race"], reg.selection_["candidate"])

ex = reg.explain()
print(ex.shares(Xte, yte))
print(ex.importance(Xte).head(8))
print(ex.main_effect("bmi", n=9))

# binary classification
X, y = load_breast_cancer(return_X_y=True, as_frame=True)
Xtr2, Xte2, ytr2, yte2 = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
clf = MJBoostClassifier(selection="pruned").fit(Xtr2, ytr2)
print("breast cancer test accuracy:", np.mean(clf.predict(Xte2) == yte2))

try:                                   # figures (pip install "mjboost[plot]")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
    ex.plot_main("bmi", ax=axes[0])
    top = ex.importance(Xte).query("kind == 'pair'")["term"].iloc[0].split(" x ")
    ex.plot_pair(top[0], top[1], ax=axes[1])
    ex.plot_shares(Xte, ax=axes[2])
    fig.tight_layout()
    fig.savefig("mjboost_diabetes.png", dpi=150)
    print("figure: mjboost_diabetes.png")
except ImportError:
    pass
