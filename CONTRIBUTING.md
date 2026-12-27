# Contributing

Bug reports, questions and pull requests are welcome. For a larger change, please open an issue first.

```bash
git clone https://github.com/a4glabs/mjboost && cd mjboost
python -m venv .venv && . .venv/bin/activate
pip install ".[test,numba]"         # builds the C++ kernels when a C++17 compiler is there
python -c "import mjboost._kernels as k; print(k.backend)"      # cpp or numba
pytest tests
```

- The unit fits exist twice: `src/mjboost/_cpp/` (C++) and `src/mjboost/_numba.py`. They give the same results bit for bit, and
  `tests/test_kernels.py` checks it. A change to one needs the same change in the other.
- `MJBOOST_KERNELS=cpp` or `numba` forces one of them, `MJBOOST_ISA=0`, `1` or `2` caps the instruction set of the C++ version.
- Results must not depend on `n_jobs`. Comparisons of two fits in the tests use `same()`, which allows small differences only
  where numpy runs on Apple's Accelerate library.
