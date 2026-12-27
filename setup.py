"""The C++ kernels (everything else is in pyproject.toml).

By default they are built when a compiler is there; without one the package installs without them and uses numba.
MJBOOST_PURE=1      leave them out (the platform-independent wheel)
MJBOOST_WHEEL=1     release build: fail when they do not compile, tag the wheel with MJBOOST_PLAT if given
"""
import os
import sys

from setuptools import Extension, setup

ext, wheel = [], {}
if os.environ.get("MJBOOST_PURE") != "1":
    release = os.environ.get("MJBOOST_WHEEL") == "1"
    if sys.platform == "win32":
        cflags, ldflags = ["/std:c++17", "/O2", "/fp:precise"], []
    else:           # the results rely on unfused products and on sums in the written order
        cflags = ["-std=c++17", "-O3", "-ffp-contract=off", "-fno-math-errno", "-fno-trapping-math", "-fvisibility=hidden",
                  "-g0"]
        ldflags = ["-pthread"]
        if release and sys.platform == "linux":
            ldflags += ["-static-libstdc++", "-static-libgcc", "-Wl,-s"]
    ext = [Extension("mjboost._ckernels", ["src/mjboost/_cpp/kernels.cpp"], depends=["src/mjboost/_cpp/kernels.inc"],
                     define_macros=[("Py_LIMITED_API", "0x03090000")], py_limited_api=True, language="c++",
                     extra_compile_args=cflags, extra_link_args=ldflags, optional=not release)]
    wheel = {"py_limited_api": "cp39"}
    if os.environ.get("MJBOOST_PLAT"):
        wheel["plat_name"] = os.environ["MJBOOST_PLAT"]
setup(ext_modules=ext, options={"bdist_wheel": wheel})
