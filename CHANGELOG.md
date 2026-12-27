# Changelog

- **Unreleased**: public repository, user guide, project links in the package metadata. No change to the models.
  The C++ kernels also build with GCC 8. On Intel Macs pip takes the last numba version with wheels for them, instead of
  trying to build a newer one.
- **0.4.0** (2026-12-27): the unit fits in C++ (Linux wheel): no compilation at the first fit, less time per fit, and
  threads when there are more cores than fits. The predictions equal those of the numba version bit for bit.
- **0.3.0** (not released on its own): the two races share their common fits, so the default setting takes less time
  for the same model (its predictions equal those of 0.2.0 bit for bit); `selection="fast"`, `eval_set`,
  `sample_weight`, `feature_importances_`, `save_model` / `load_model`; `n_jobs=-1` uses every core (it ran one
  process before).
- **0.2.0** (2026-11-19): multiclass classification (softmax loss, one unit per class and round, a multinomial
  backbone, per-class explanations with `explain(class_=...)`). Regression and binary classification are unchanged:
  their fits equal those of 0.1.0 bit for bit.
- **0.1.0** (2026-11-19): first release (regression and binary classification).
