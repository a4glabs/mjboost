"""The compiled kernels of the unit fits: the C++ library when this installation has it, else the numba version
(_numba.py). Both give the same results bit for bit. MJBOOST_KERNELS=cpp or =numba in the environment forces one;
MJBOOST_ISA=0, 1 or 2 caps the instruction set of the C++ library (baseline, AVX2, AVX-512)."""
import ctypes
import importlib.machinery
import os

import numpy as np

_DP, _IP = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64)
_D, _I, _L = ctypes.c_double, ctypes.c_int, ctypes.c_int64
threads = 1             # threads of one unit fit; set by the fit that runs (KAUnitBoost)


def _dp(a):
    return a.ctypes.data_as(_DP)


def _ip(a):
    return a.ctypes.data_as(_IP)


def _f(a):
    return np.ascontiguousarray(a, dtype=np.float64)


def _i(a):
    return np.ascontiguousarray(a, dtype=np.int64)


def _library():
    """The loaded library, or None when this installation has none that works here."""
    here = os.path.dirname(os.path.abspath(__file__))
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        path = os.path.join(here, "_ckernels" + suffix)
        if os.path.exists(path):
            break
    else:
        return None
    lib = ctypes.CDLL(path)
    import scipy.linalg.cython_lapack as lapack
    name, pointer = ctypes.pythonapi.PyCapsule_GetName, ctypes.pythonapi.PyCapsule_GetPointer
    name.restype, name.argtypes = ctypes.c_char_p, [ctypes.py_object]
    pointer.restype, pointer.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    ptr = []
    for f in ("dpotrf", "dgelsd"):
        cap = lapack.__pyx_capi__[f]
        sig = name(cap)
        if b"int *" not in sig or b"int64" in sig or b"long" in sig:        # 32-bit LAPACK integers only
            return None
        ptr.append(pointer(cap, sig))
    lib.mjb_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p, _I]
    lib.isa = lib.mjb_init(ptr[0], ptr[1], int(os.environ.get("MJBOOST_ISA", 2)))
    lib.limits = tuple(lib.mjb_limit(q) for q in range(3))
    for f, args in dict(
            mjb_inner_z=[_IP, _DP, _DP, _DP, _L, _I, _I, _DP, _I],
            mjb_design_t_vec=[_IP, _DP, _DP, _DP, _L, _I, _I, _DP],
            mjb_spline_eval=[_DP, _L, _DP, _I, _DP, _DP, _I],
            mjb_gram_multi=[_IP, _DP, _IP, _DP, _DP, _L, _I, _I, _I, _I, _DP, _DP, _DP, _I],
            mjb_fit_unit=[_IP, _DP, _DP, _L, _I, _I, _DP, _DP, _DP, _I, _IP, _I, _IP, _I, _DP, _D, _D, _DP, _I, _I, _I, _D,
                          _L, _L, _I, _I, _DP, _I, _DP, _DP, _IP, _DP]).items():
        fn = getattr(lib, f)
        fn.argtypes, fn.restype = args, None
    lib.mjb_fit_unit.restype = _D
    return lib


_want = os.environ.get("MJBOOST_KERNELS", "")
if _want not in ("", "cpp", "numba"):
    raise ValueError("MJBOOST_KERNELS must be cpp or numba")
_lib = None if _want == "numba" else _library()
if _want == "cpp" and _lib is None:
    raise ImportError("this installation of mjboost has no C++ kernels that work here")
backend = "cpp" if _lib is not None else "numba"

if _lib is None:
    try:
        from ._numba import design_t_vec, fit_unit, gram_multi, inner_z, spline_eval        # noqa: F401
    except ImportError as e:
        raise ImportError("mjboost was installed without its C++ kernels and needs numba instead: pip install numba") from e
else:
    def inner_z(idx, val, mean, a):
        """Centered inner projection z = Bc a from the nonzeros of the uncentered design."""
        idx, val, mean, a, out = _i(idx), _f(val), _f(mean), _f(a), np.empty(len(idx))
        _lib.mjb_inner_z(_ip(idx), _dp(val), _dp(mean), _dp(a), idx.shape[0], idx.shape[1], len(a), _dp(out), threads)
        return out

    def design_t_vec(idx, val, mean, r):
        """Bc' r for the centered inner design, from the nonzeros of the uncentered one."""
        idx, val, mean, r, out = _i(idx), _f(val), _f(mean), _f(r), np.empty(len(mean))
        _lib.mjb_design_t_vec(_ip(idx), _dp(val), _dp(mean), _dp(r), idx.shape[0], idx.shape[1], len(mean), _dp(out))
        return out

    def spline_eval(x, t, k, c):
        """Cubic spline sum_j c_j B_j(x) with constant extrapolation."""
        x, t, c = _f(x), _f(t), _f(c)
        out = np.empty(x.size)
        _lib.mjb_spline_eval(_dp(x), x.size, _dp(t), int(k), _dp(c), _dp(out), threads)
        return out

    def gram_multi(idx, val, slots, W, U, K):
        """Uncentered weighted Grams (upper triangle) and weighted column sums over the given nonzero slots, which
        must come in whole features (four slots each)."""
        idx, val, slots, W, U = _i(idx), _f(val), _i(slots), _f(W), _f(U)
        if len(slots) > _lib.limits[2]:
            raise ValueError(f"more than {_lib.limits[2] // 4} inputs in one unit; lower max_inputs_per_unit")
        V, K = W.shape[1], int(K)
        G, sw, su = np.empty((K, K, V)), np.empty((K, V)), np.empty((K, V))
        _lib.mjb_gram_multi(_ip(idx), _dp(val), _ip(slots), _dp(W), _dp(U), idx.shape[0], idx.shape[1], len(slots), K, V,
                            _dp(G), _dp(sw), _dp(su), threads)
        return G, sw, su

    def fit_unit(idx, val, mean, r, sw, A0, feats, blocks, P, lam_in, lam_out, probs, n_als, n_als_prune, prune_tol, w0,
                 w1, deg, refit_top, rank_pruned, rr):
        """One KA unit; arguments and results as in _numba.fit_unit."""
        idx, val, mean, r, sw, A0, P = _i(idx), _f(val), _f(mean), _f(r), _f(sw), _f(A0), _f(P)
        feats, blocks, probs, rr = _i(feats), _i(blocks), _f(probs), _f(rr)
        (V, K), nq = A0.shape, len(probs)
        if deg != 3 or V > _lib.limits[0] or nq > _lib.limits[1] or 4 * len(feats) > _lib.limits[2]:
            raise ValueError(f"the unit fit takes cubic splines, at most {_lib.limits[0]} initializations, "
                             f"{_lib.limits[1] - 2} outer knots and {_lib.limits[2] // 4} inputs")
        a, t, k, c = np.empty(K), np.empty(nq + 6), np.zeros(1, np.int64), np.empty(nq + 2)
        loss = _lib.mjb_fit_unit(_ip(idx), _dp(val), _dp(mean), idx.shape[0], idx.shape[1], K, _dp(r), _dp(sw), _dp(A0), V,
                                 _ip(feats), len(feats), _ip(blocks), len(blocks) - 1, _dp(P), float(lam_in), float(lam_out),
                                 _dp(probs), nq, int(n_als), int(n_als_prune), float(prune_tol), int(w0), int(w1),
                                 int(refit_top), int(bool(rank_pruned)), _dp(rr), threads, _dp(a), _dp(t), _ip(k), _dp(c))
        return loss, a, t, int(k[0]), c


# Used only by options outside the default path: numpy versions, no compiled code needed
def rows_gram(i0, B, r, nb):
    """Banded Gram (upper triangle) and G'r of a B-spline design given by its nonzeros."""
    G, g, d1 = np.zeros((nb, nb)), np.zeros(nb), B.shape[1]
    for a in range(d1):
        g += np.bincount(i0 + a, B[:, a] * r, minlength=nb)
        for b in range(a, d1):
            G[np.arange(nb - b + a), np.arange(b - a, nb)] += np.bincount(i0 + a, B[:, a] * B[:, b],
                                                                         minlength=nb)[:nb - b + a]
    return G, g


def rows_apply(i0, B, c):
    return (B * c[i0[:, None] + np.arange(B.shape[1])]).sum(axis=1)


def bspl_rows(x, t, k, nb):
    """First nonzero index, the k + 1 nonzero B-spline values and first derivatives at every x clamped to
    [t_k, t_nb]; derivatives zero outside."""
    from scipy.interpolate import BSpline
    xc = np.clip(x, t[k], t[nb])
    M = BSpline.design_matrix(xc, t, k, extrapolate=True)
    i0, B = M.indices.reshape(-1, k + 1)[:, 0].astype(np.int64), M.data.reshape(-1, k + 1)
    L = BSpline.design_matrix(xc, t[1:-1], k - 1, extrapolate=True).toarray()
    w1 = t[k + 1:nb + k] - t[1:nb]
    q = np.divide(k * L, w1[None, :], out=np.zeros_like(L), where=w1[None, :] > 0)
    dense = np.zeros((len(x), nb))
    dense[:, 1:] += q
    dense[:, :-1] -= q
    dB = np.take_along_axis(dense, i0[:, None] + np.arange(k + 1), axis=1)
    dB[(x < t[k]) | (x > t[nb])] = 0.0
    return i0, B, dB
