# chess-ml

Human vs. Engine (BOT) chess player-game detector conditioned on player rating (Elo), built with strict game-level leakage prevention and interpretable behavioral signals.

## Objective

Detect whether a player-game (`(game_id, color)`) was played by a human or an engine/BOT while accounting for player strength (Elo rating):

- **`0`** — Human
- **`1`** — Engine / BOT

## v1 Baseline Results — Behavioral Timing (`06_eval_and_test.ipynb`)

Our completed v1 baseline trains `XGBClassifier` on post-opening (`ply >= 11`) player-game timing aggregates **without** game-format metadata (`inc_sec`, `base_sec`, `time_control_cat`), using Elo-matched 10× downsampling strictly inside the training split and freezing a validation-tuned threshold `t* = 0.8100` (chosen on `val_pg_df` for `≤ 1%` human FPR in the `2500+` Elo band).

Dataset slice: `MAX_GAMES = 25,000` (`24,824` games kept; `1,667,924` moves) → Train `1,827` player-games (`9.25%` BOT), Val `9,838` (`0.7319%` BOT), Held-out Test `9,875` (`0.6785%` BOT, `67` BOT / `9,808` human).

### Held-Out Test (`test_pg_df`, evaluated once)

| Model | Threshold | PR-AUC | Lift vs. Base (`0.0068`) | BOT Precision | BOT Recall | BOT F1 | Macro F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DummyClassifier(most_frequent)` | — | `0.0068` | `1.0x` | `0.0000` | `0.0000` | `0.0000` | `0.4983` |
| Player-game XGB (timing, no format) | `0.5000` (default) | `0.7543` | `111.2x` | `0.3484` | `0.8060` | `0.4865` | `0.7403` |
| Player-game XGB (timing, no format) | `0.8100` (val-tuned `t*`) | **`0.7543`** | **`111.2x`** | **`0.6104`** | **`0.7015`** | **`0.6528`** | **`0.8251`** |

Weighted F1 at `t* = 0.8100`: `0.9951` (human precision `0.9980`, recall `0.9969`, F1 `0.9974`).

### Held-Out Test Elo-Band Slices (`t* = 0.8100`)

Human FPR stays **below 1% across all four Elo bands**:

| Elo Band | Player-Games | True BOT | Human FP | Human FPR | BOT Precision | BOT Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `<1500` | `3,494` | `11` | `3` | `0.09%` | `0.7692` | `0.9091` |
| `1500–2000` | `4,408` | `22` | `12` | `0.27%` | `0.5200` | `0.5909` |
| `2000–2500` | `1,821` | `12` | `14` | `0.77%` | `0.3333` | `0.5833` |
| `2500+` | `152` | `22` | `1` | `0.77%` | `0.9444` | `0.7727` |

### Key v1 Limitation: `%eval` BOT Scarcity

In the `MAX_GAMES = 25,000` slice, Lichess `%eval` annotations (user-requested engine analysis) covered `2,349 / 24,651` human games (`9.53%`) but only **`9 / 173` BOT games (`5.20%`)**. After splitting by `game_id`, the `has_eval` subset contained only `9` BOT player-games in train, **`1` BOT player-game in validation** (`975` total), and `3` in test (`900` total) — too sparse to reliably evaluate centipawn-loss (CPL) features in v1.

## v2 Roadmap — Inspectable Two-Signal Detector (IPR-Inspired)

v2 builds an Intrinsic Performance Rating (IPR)–inspired, inspectable detector combining **behavioral timing cadence** with **move-quality consistency**:

1. **Stream a larger game slice for `%eval` BOT support:** Scale beyond `MAX_GAMES = 25,000` via streaming PGN ingestion until the `has_eval` validation and test splits contain enough BOT games for statistically meaningful evaluation (while tracking `%eval` coverage bias between human and BOT games).
2. **Engineer complementary two-signal features:**
   - *Timing signal:* Move-time entropy and lag autocorrelation to capture robotic pacing and lack of human complexity adaptation.
   - *Move-quality signal:* Elo-normalized CPL consistency z-scores (comparing a player-game's post-opening accuracy/blunder stability against the distribution expected for their rating band).
3. **Ship an inspectable CLI/app:** Provide a clean command-line tool or lightweight app that scores a player-game and **explains why it was flagged**—breaking down the timing vs. CPL contributions, Elo-band context, and notable anomalous moves rather than outputting an opaque probability.

## Methodology & Standards

- **Domain framing:** Move quality and pacing vary strongly with player Elo; conditioning on rating helps distinguish strong human play from engine/BOT play.
- **Leakage prevention:** Split train/validation/test sets **by `game_id`** (`split_by_game_id` / group-aware splitting) **before** resampling, aggregation, imputers, scalers, encoders, threshold tuning, or fitting so moves from the same game never cross splits.
- **Pipelines:** Wrap preprocessing and modeling inside `sklearn.pipeline.Pipeline` / `ColumnTransformer` to keep CV folds isolated.
- **Baseline:** Benchmark all models against a dummy majority-class baseline (`DummyClassifier(strategy="most_frequent")`).
- **Evaluation:** Report PR-AUC, lift over base rate, per-class precision/recall/F1 alongside macro/weighted averages, and Elo-band error slices (`<1500`, `1500–2000`, `2000–2500`, `2500+`).

## Repository Layout

Data is stored **solely locally** and is not committed to Git, which is why `data/raw/` and `data/processed/` are listed in [`.gitignore`](.gitignore).

```text
data/raw/         # Read-only raw datasets (local only, gitignored)
data/processed/   # Derived datasets (local only, gitignored)
models/           # Saved model artifacts (gitignored)
notebooks/        # Exploration, ablations, and evaluation (01–06)
src/              # Reusable data loading and preprocessing modules
tests/            # pytest checks
```

## Setup & Tests

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
```
