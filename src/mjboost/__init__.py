"""MJBoost: gradient boosting with Kolmogorov-Arnold units for interpretable regression and classification
(binary and multiclass) beyond pairwise interactions.

    from mjboost import MJBoostRegressor
    model = MJBoostRegressor().fit(X_train, y_train)
    model.predict(X_test)
    model.save_model("model.mjb"); model = mjboost.load_model("model.mjb")
    ex = model.explain()          # exact functional ANOVA: main effects, pair effects, higher-order part
"""
from ._estimators import MJBoostClassifier, MJBoostRegressor
from ._explain import Explanation
from ._io import load_model

__version__ = "0.4.0"
__all__ = ["MJBoostRegressor", "MJBoostClassifier", "Explanation", "load_model", "__version__"]
