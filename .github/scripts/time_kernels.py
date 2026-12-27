"""Time of the same small fits with the C++ kernels and with numba, one process each, side by side on this machine."""
import os
import subprocess
import sys

FIT = """
import sys, time, numpy as np, mjboost, mjboost._kernels as K
r = np.random.default_rng(0); X = r.random((3000, 8))
y = np.sin(6 * X[:, 0] * X[:, 1]) + X[:, 2] * X[:, 3] * X[:, 4] + 0.1 * r.normal(size=len(X))
def fit(n):
    t = time.perf_counter(); mjboost.MJBoostRegressor(selection="fast").fit(X[:n], y[:n]); return time.perf_counter() - t
cold = fit(200)
print(f"{K.backend:6s} instruction set {getattr(K._lib, 'isa', '-')}: first small fit {cold:5.1f} s, "
      f"3,000 rows {min(fit(3000) for _ in range(2)):5.1f} s", flush=True)
"""
for kernels, isa in [("cpp", "2"), ("cpp", "0"), ("numba", "2")]:
    env = dict(os.environ, MJBOOST_KERNELS=kernels, MJBOOST_ISA=isa, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1")
    subprocess.run([sys.executable, "-c", FIT], check=True, env=env)
