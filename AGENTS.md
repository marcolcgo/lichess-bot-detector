# Project Rules & Standards

## Engineering & Reproducibility
- Keep all dependencies in requirements.txt and ask before installing new packages.
- Put reusable data loading, feature engineering, training, and evaluation logic in src/ as small functions; keep notebooks/ for exploration and plots.
- Treat data/raw/ as read-only; never overwrite raw files in place. Keep data files strictly local (never commit raw or processed data; keep them in .gitignore).
- Add or update pytest checks in tests/ when changing data processing or pipelines.

## ML Rigor & Baselines
- Split train/validation/test (using time- or group-aware splits when applicable) BEFORE fitting imputers, scalers, encoders, or selectors.
- Use sklearn.pipeline.Pipeline / ColumnTransformer so cross-validation folds stay isolated.
- Report a dummy baseline (mean/median or stratified/most-frequent) alongside model metrics.
- Use problem-matched metrics (per-class precision/recall/F1 plus macro/weighted averages for imbalanced classification; MAE/RMSE alongside R^2 for regression).

## Avoiding Generic Wrappers
- Avoid thin API wrappers or copy-pasted tutorial scripts.
- Before modeling, note: (1) the domain-specific feature or framing, (2) leakage risks, and (3) how errors/failure modes will be inspected.

## Misc.
- Include brief, beginner-friendly inline comments explaining both ML logic (e.g., leakage checks, split rationale, baselines, feature math) and key code functionality (in scripts, pipelines, and tests).