# chess-ml

Human vs. Engine Chess Move Classifier that accounts for player ELO rating.

## Objective

Predict whether a chess move was played by a human or an engine while conditioning on player strength (ELO rating):

- **`0`** — Human
- **`1`** — Engine

## Methodology & Standards

- **Domain framing:** Move quality varies strongly with player ELO; modeling moves alongside rating helps distinguish strong human play from engine play.
- **Leakage prevention:** Split train/validation/test sets **by `game_id`** (e.g., `GroupShuffleSplit` / `GroupKFold`) **before** fitting any imputers, scalers, encoders, or selectors so moves from the same game never cross splits.
- **Pipelines:** Wrap preprocessing and modeling inside `sklearn.pipeline.Pipeline` / `ColumnTransformer` to keep CV folds isolated.
- **Baseline:** Benchmark all models against a dummy majority-class baseline (`DummyClassifier(strategy="most_frequent")`).
- **Evaluation:** Report per-class precision, recall, and F1 alongside macro and weighted averages, and inspect failure modes across ELO bands.

## Repository Layout

Data is stored **solely locally** and is not committed to Git, which is why `data/raw/` and `data/processed/` are listed in [`.gitignore`](.gitignore).

```text
data/raw/         # Read-only raw datasets (local only, gitignored)
data/processed/   # Derived datasets (local only, gitignored)
models/           # Saved model artifacts (gitignored)
notebooks/        # Exploration and plots
src/              # Reusable data, feature, training, and evaluation modules
tests/            # pytest checks
```

## Setup & Tests

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```
