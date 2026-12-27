"""Saving and loading a fitted model without pickle.

The file is a NumPy .npz with two entries: `header`, a JSON text describing the objects, and `data`, the numbers
of every array back to back. Loading reads JSON and numbers only: it never runs code from the file, and only the
classes listed below can be rebuilt. The predictions of the loaded model equal those of the saved one bit for bit.
"""
import json
import numpy as np
import pandas as pd

from . import _core, _prep

FORMAT = 1
_SKIP = {"_state", "_w", "_sw", "_sp_idx", "_sp_val", "_bb_pre", "_add_cho", "_feats_now", "_lam_add", "_val_sq_",
         "_rng", "_rng_screen", "_scaler", "cv_detail_"}          # training leftovers (and what is rebuilt on loading)


def _classes():
    from . import _estimators as e
    return {c.__name__: c for c in (_core.KAUnitBoost, _core._Basis1D, _core._CatBasis, _core._Unit, _core._AddUnit,
                                    _core._Additive, _prep.TabularPrep, e.MJBoostRegressor, e.MJBoostClassifier)}


class _Writer:
    def __init__(self):
        self.names = {c: n for n, c in _classes().items()}
        self.objects, self.seen, self.keep = [], {}, []
        self.chunks, self.size = [], 0

    def array(self, a):
        a = np.ascontiguousarray(a) if a.ndim else a
        b = a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()
        out = [a.dtype.newbyteorder("<").str, list(a.shape), self.size]
        self.chunks.append(b)
        self.size += len(b)
        return out

    def enc(self, v):
        if v is None or isinstance(v, (bool, str)):
            return v
        if isinstance(v, np.bool_):
            return {"g": ["|b1", bool(v)]}
        if isinstance(v, np.generic) and v.dtype.kind in "iuf":
            return {"g": [v.dtype.str, self.enc(v.item())]}
        if isinstance(v, int):
            return v
        if isinstance(v, float):
            return v if np.isfinite(v) else {"f": repr(v)}
        if type(v) not in self.names and not isinstance(v, (np.ndarray, list, tuple, dict, set, frozenset, pd.Index)):
            raise TypeError(f"save_model cannot store a value of type {type(v).__name__} ({v!r}); category levels and "
                            "class labels must be strings, numbers or booleans. Use pickle for other types.")
        if id(v) in self.seen:                          # shared objects (the units of the fold models) once
            return {"r": self.seen[id(v)]}
        i = self.seen[id(v)] = len(self.objects)
        self.keep.append(v)
        self.objects.append(None)
        if isinstance(v, np.ndarray):
            if v.dtype.kind in "biuf":
                o = {"a": self.array(v)}
            elif v.dtype.kind in "OU":
                o = {"o": [v.dtype.str, list(v.shape), [self.enc(x) for x in v.ravel().tolist()]]}
            else:
                raise TypeError(f"save_model cannot store an array of type {v.dtype}")
        elif isinstance(v, pd.Index):
            o = {"i": [self.enc(x) for x in v]}
        elif isinstance(v, dict):
            o = {"d": [[self.enc(k), self.enc(x)] for k, x in v.items()]}
        elif isinstance(v, (list, tuple, set, frozenset)):
            tag = {list: "l", tuple: "t", set: "s", frozenset: "z"}.get(type(v))
            if tag is None:
                raise TypeError(f"save_model cannot store a value of type {type(v).__name__}")
            o = {tag: [self.enc(x) for x in v]}
        else:
            o = {"c": [self.names[type(v)], [[k, self.enc(x)] for k, x in vars(v).items() if k not in _SKIP]]}
        self.objects[i] = o
        return {"r": i}


class _Reader:
    def __init__(self, objects, data):
        self.classes, self.objects, self.data = _classes(), objects, data
        self.done = {}

    def dec(self, v):
        if not isinstance(v, dict):
            return v
        (tag, x), = v.items()
        if tag == "g":
            return np.dtype(x[0]).type(self.dec(x[1]))
        if tag == "f":
            return float(x)
        if x not in self.done:
            self.done[x] = None                 # filled below; the stored graph has no cycles
            self.done[x] = self.build(self.objects[x])
        return self.done[x]

    def build(self, o):
        (tag, x), = o.items()
        if tag == "a":
            dt, shape, start = np.dtype(x[0]), tuple(x[1]), int(x[2])
            if dt.kind not in "biuf":
                raise ValueError("not a valid mjboost model file")
            n = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
            if start < 0 or n < 0 or start + n > len(self.data):
                raise ValueError("the model file is truncated")
            return np.frombuffer(self.data[start:start + n].tobytes(), dt).reshape(shape).astype(dt.newbyteorder("="))
        if tag == "o":
            if np.dtype(x[0]).kind == "U":
                return np.array([self.dec(q) for q in x[2]], dtype=x[0]).reshape(x[1])
            a = np.empty(len(x[2]), dtype=object)
            for i, q in enumerate(x[2]):
                a[i] = self.dec(q)
            return a.reshape(x[1])
        if tag == "i":
            return pd.Index([self.dec(q) for q in x], dtype=object)
        if tag == "d":
            return {self.dec(k): self.dec(q) for k, q in x}
        if tag in "ltsz":
            return {"l": list, "t": tuple, "s": set, "z": frozenset}[tag](self.dec(q) for q in x)
        if tag == "c":
            c = self.classes[x[0]]
            obj = c.__new__(c)
            for k, q in x[1]:
                obj.__dict__[k] = self.dec(q)
            return obj
        raise ValueError("not a valid mjboost model file")


def save_model(estimator, path):
    from . import __version__
    w = _Writer()
    root = w.enc(estimator)
    head = json.dumps(dict(format=FORMAT, mjboost=__version__, root=root, objects=w.objects), allow_nan=False)
    with open(path, "wb") as f:                 # an open file: np.savez would append .npz to the name
        np.savez_compressed(f, header=np.frombuffer(head.encode("utf-8"), np.uint8),
                            data=np.frombuffer(b"".join(w.chunks), np.uint8))


def load_model(path):
    """The estimator saved by `estimator.save_model(path)`."""
    try:
        with np.load(path, allow_pickle=False) as z:
            head, data = json.loads(z["header"].tobytes().decode("utf-8")), z["data"]
        fmt = head["format"]
    except (KeyError, ValueError, TypeError) as e:
        raise ValueError(f"{path} is not an mjboost model file") from e
    if fmt > FORMAT:
        raise ValueError(f"{path} was written by mjboost {head.get('mjboost')}, which is newer than this one")
    est = _Reader(head["objects"], data).dec(head["root"])
    prep = getattr(est, "prep_", None)
    if prep is not None:
        prep.rebuild_scaler()
    return est
