"""Tabular inputs -> the model matrix of MJBoost, learned from the training rows only.

numeric columns      kept as float with NaN (the model gives a missing value a coefficient of its own);
                     standardized with the mean and standard deviation of the observed training values;
                     dropped when they have no observed training value, or a single value and no NaN
categorical columns  integer codes of the training levels in sorted order; a missing value stays NaN (a level
                     of its own when it occurs in training), a level not seen in training gets a code that no
                     training level has (the model then gives it the reference value); dropped when they have
                     a single training level (counting a missing value as a level)
The model matrix holds the numeric columns first, then the categorical ones, each group in input order.
"""
import numpy as np
import pandas as pd

UNSEEN = -2.0          # code of a level not seen in training (never a training code; NaN is the level -1)


def _as_frame(X, names=None):
    if isinstance(X, pd.DataFrame):
        return X
    if isinstance(X, pd.Series):
        return X.to_frame()
    A = np.asarray(X)
    if A.ndim == 1:
        A = A[:, None]
    if A.ndim != 2:
        raise ValueError(f"X must be two-dimensional, got shape {A.shape}")
    cols = names if names is not None and len(names) == A.shape[1] else [f"x{j}" for j in range(A.shape[1])]
    return pd.DataFrame(A, columns=cols)


def _is_categorical(s: pd.Series) -> bool:
    return (isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(s.dtype)
            or pd.api.types.is_bool_dtype(s.dtype) or pd.api.types.is_string_dtype(s.dtype))


class TabularPrep:
    """Learns the column treatment on the training data; `transform` maps new rows to the model matrix."""

    def __init__(self, cat_features="auto"):
        self.cat_features = cat_features

    # -- fitting --------------------------------------------------------------------------------------
    def fit_transform(self, X):
        df = _as_frame(X)
        self.input_is_frame_ = isinstance(X, pd.DataFrame)
        self.feature_names_in_ = [str(c) for c in df.columns]
        if len(set(self.feature_names_in_)) != len(self.feature_names_in_):
            raise ValueError("column names must be unique")
        cat = self._resolve_cat(df)
        num_names = [c for c in self.feature_names_in_ if c not in cat]
        cat_names = [c for c in self.feature_names_in_ if c in cat]
        cols = dict(zip(self.feature_names_in_, df.columns))

        # numeric block (the order of operations follows the experiments of the paper: drop columns
        # without observed values, then constant columns without NaN, then standardize a C-ordered copy)
        blocks, self.dropped_ = [], []
        self.num_names_, self.mean_, self.scale_ = [], np.zeros(0), np.ones(0)
        if num_names:
            A = np.column_stack([pd.to_numeric(df[cols[c]], errors="raise").to_numpy(dtype=float)
                                 for c in num_names])
            obs = ~np.isnan(A).all(axis=0)
            self.dropped_ += [c for c, k in zip(num_names, obs) if not k]
            names = [c for c, k in zip(num_names, obs) if k]
            A = A[:, obs]
            if A.shape[1]:
                live = (np.nanstd(A, axis=0) > 0) | np.isnan(A).any(axis=0)
                self.dropped_ += [c for c, k in zip(names, live) if not k]
                A = np.ascontiguousarray(A[:, live])
                self.num_names_ = [c for c, k in zip(names, live) if k]
                if A.shape[1]:
                    from sklearn.preprocessing import StandardScaler
                    sc = StandardScaler().fit(A)                 # NaN ignored in fit, kept in transform
                    self.mean_, self.scale_ = sc.mean_.copy(), sc.scale_.copy()
                    blocks.append(sc.transform(A))
                    self._scaler = sc
        # categorical block
        self.cat_names_, self.levels_ = [], {}
        for c in cat_names:
            s = df[cols[c]]
            nonnull = s[s.notna()]
            if isinstance(s.dtype, pd.CategoricalDtype):            # its own category order, used levels only
                used = set(nonnull.unique())
                levels = pd.Index([v for v in s.cat.categories if v in used], dtype=object)
            else:                                                    # sorted levels
                levels = pd.Index(pd.Categorical(nonnull.to_numpy()).categories, dtype=object)
            has_nan = bool(s.isna().any())
            if len(levels) + has_nan < 2:
                self.dropped_.append(c)
                continue
            self.cat_names_.append(c)
            self.levels_[c] = levels
            blocks.append(self._codes(s, levels)[:, None])
        self.model_names_ = self.num_names_ + self.cat_names_
        if not self.model_names_:
            raise ValueError("no usable input column (all are constant or empty)")
        self.cat_idx_ = list(range(len(self.num_names_), len(self.model_names_)))
        self.train_nan_ = {}
        Z = blocks[0] if len(blocks) == 1 else np.ascontiguousarray(np.column_stack(blocks))
        for j, c in enumerate(self.model_names_):
            self.train_nan_[c] = bool(np.isnan(Z[:, j]).any())
        return Z

    def rebuild_scaler(self):
        """The fitted StandardScaler from its stored mean and scale (after load_model)."""
        if self.num_names_:
            from sklearn.preprocessing import StandardScaler
            sc = StandardScaler()
            sc.mean_, sc.scale_ = self.mean_.copy(), self.scale_.copy()
            sc.var_, sc.n_features_in_, sc.n_samples_seen_ = sc.scale_ ** 2, len(sc.mean_), 1
            self._scaler = sc

    def _resolve_cat(self, df):
        names = self.feature_names_in_
        if self.cat_features is None:
            return set()
        if isinstance(self.cat_features, str):
            if self.cat_features != "auto":
                raise ValueError("cat_features must be 'auto', None or a list of column names / indices")
            return {c for c, col in zip(names, df.columns) if _is_categorical(df[col])}
        out = set()
        for c in self.cat_features:
            if isinstance(c, (int, np.integer)) and not isinstance(c, bool):
                out.add(names[int(c)])
            elif str(c) in names:
                out.add(str(c))
            else:
                raise ValueError(f"cat_features: unknown column {c!r}")
        # columns that cannot be numeric are categorical in any case
        out |= {c for c, col in zip(names, df.columns) if c not in out and _is_categorical(df[col])}
        return out

    @staticmethod
    def _codes(s: pd.Series, levels: pd.Index) -> np.ndarray:
        nan = s.isna().to_numpy()
        code = levels.get_indexer(pd.Index(s.to_numpy(dtype=object), dtype=object)).astype(float)
        code[(code < 0) & ~nan] = UNSEEN
        code[nan] = np.nan
        return code

    # -- transforming new rows ------------------------------------------------------------------------
    def frame(self, X):
        """X as a DataFrame with the training columns (an array is read in the training column order)."""
        if isinstance(X, pd.DataFrame):
            missing = [c for c in self.model_names_ if c not in set(map(str, X.columns))]
            if missing:
                raise ValueError(f"columns missing from X: {missing}")
            return X.rename(columns=str)
        df = _as_frame(X, self.feature_names_in_)
        if df.shape[1] != len(self.feature_names_in_):
            raise ValueError(f"X has {df.shape[1]} columns, the model was fit on {len(self.feature_names_in_)}")
        df.columns = self.feature_names_in_
        return df

    def transform(self, X):
        df = self.frame(X)
        blocks = []
        if self.num_names_:
            A = np.ascontiguousarray(np.column_stack(
                [pd.to_numeric(df[c], errors="raise").to_numpy(dtype=float) for c in self.num_names_]))
            blocks.append(self._scaler.transform(A))
        for c in self.cat_names_:
            blocks.append(self._codes(df[c], self.levels_[c])[:, None])
        return blocks[0] if len(blocks) == 1 else np.ascontiguousarray(np.column_stack(blocks))

    # -- raw values <-> model values of one column (for the explanations) -----------------------------
    def to_model(self, name, values):
        j = self.model_names_.index(name)
        if name in self.levels_:
            return self._codes(pd.Series(list(values), dtype=object), self.levels_[name])
        v = np.asarray(values, dtype=float)
        return (v - self.mean_[j]) / self.scale_[j]

    def to_raw(self, name, z):
        j = self.model_names_.index(name)
        if name in self.levels_:
            lv = self.levels_[name]
            return np.array([lv[int(k)] if np.isfinite(k) and 0 <= k < len(lv) else None for k in z], dtype=object)
        return np.asarray(z, dtype=float) * self.scale_[j] + self.mean_[j]
