# chess-ml

Human vs. Engine (BOT) chess player-game detector conditioned on player rating (Elo), built with strict leakage prevention, interpretable chess-player signals, a Streamlit web app, and a lightweight CLI.

## Final v2.5 Detector — Architecture & Benchmarks

The frozen **v2.5** detector (`models/v25_ipr_detector.joblib`, 657 KB) combines three complementary signals using a username-grouped, Platt-sigmoid-calibrated `XGBClassifier` (`30` features, **zero** game-format metadata, **zero** `%eval`/`%clk` imputation):

1. **Clock & Pacing Habits** — Post-opening (`ply > 10`) think-time entropy, lag-1 autocorrelation, complexity-time correlation, clock-pressure shift, plus Elo-normalized inverse-complexity timing (`frac_sharp_crit_under_2s_z`, `trivial_vs_crit_time_ratio_z`) so fast `2500+` bullet humans are judged against `2500+` peers.
2. **Accuracy vs. Rating Peers (IPR)** — Overall and critical-position (`|prev_eval| <= 3.0` pawns) centipawn loss, near-exact (`<= 10 cp`) rate, and blunder rate converted to train-only human Elo-band z-scores.
3. **Human-Like vs. Engine-Like Choices (Maia)** — Top-5 highest-leverage critical moves scored with band-matched **Maia** ONNX models (`maia-1300/1500/1700/1900`), measuring mean human move probability and engine-only finds (`P_maia < 0.10` and `CPL <= 10 cp`).

### Multi-Game Account Rollup (`α = 0.70`)

Single games can look unusual by chance. For multi-game lookups (`N = 1–10`), calibrated single-game probabilities are combined via a **damped Bayesian log-odds rollup** (`α = 0.70`, tuned strictly on validation accounts against the train prior `0.0891`):

```text
L_acct = logit(prior) + 0.70 * sum(logit(p_i) - logit(prior))
```

### Held-Out Unseen-Account Test Benchmarks (`notebooks/09_v25_rollup_and_maia.ipynb`)

Split: hub-clustered, **zero BOT-username overlap** between train / validation / test (`eval_subset_v25.parquet`: `4,766` games, `333,329` moves, symmetric `100%` `move_uci` coverage across Lichess API and local PGN sources).

| Evaluation | Metric | v2.5 Result | Comparison |
| --- | --- | ---: | --- |
| Single-game test (`t* = 0.5934`, all unseen BOTs) | BOT Recall | **83.8%** (`0.8380`) | Precision `87.5%`, F1 `0.8561` |
| Single-game test (all unseen BOTs) | PR-AUC | **0.9249** | `12.15×` lift vs. Dummy (`0.0761`) |
| Single-game test (excl. human-mimicry BOTs) | BOT Recall / PR-AUC | **84.4%** / **0.9277** | Precision `87.5%`, F1 `0.8592` |
| Multi-game rollup (`N = 10`, `α = 0.70`, `R = 200` panels) | BOT Recall @ ≤1% 2500+ FPR | **97.0%** (`0.9699`) | PR-AUC **`0.9638`** (Dummy `0.0170`) |
| Source-confound audit (Probe B, humans only) | ROC-AUC (API vs. PGN) | **0.4892** | Random = `0.50` (no source leak) |

| Fixed-N Panel Rollup (`α = 0.70`) | BOT Recall @ ≤1% 2500+ FPR | PR-AUC |
| --- | ---: | ---: |
| `N = 1` game | `71.7%` | `0.735` |
| `N = 3` games | `89.3%` | `0.898` |
| `N = 5` games | `93.3%` | `0.935` |
| `N = 10` games | **`97.0%`** | **`0.964`** |

| Single-Game Test Elo Band (`t* = 0.5934`) | Player-Games | Human FPR | BOT Precision | BOT Recall |
| --- | ---: | ---: | ---: | ---: |
| `<1500` | `403` | `0.27%` | `96.4%` | `90.0%` |
| `1500–2000` | `1,063` | `0.93%` | `90.0%` | `84.4%` |
| `2000–2500` | `335` | `1.86%` | `57.1%` | `66.7%` |
| `2500+` | `65` | `1.64%` | `75.0%` | `75.0%` |

> **Honest Scope:** Trained and evaluated on **Lichess `BOT` vs. human** games with `%eval` and `%clk` tags — **not** selective human cheating (e.g., checking an engine on 1–2 moves in a single game). Flags are explainable screening prompts, never automated proof.

## Run Locally — Streamlit App & CLI

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt      # lean pinned runtime deps (or requirements-dev.txt for notebooks)

# Launch the interactive web app
streamlit run app.py

# Or run the lightweight CLI (same plain-English explanation in the terminal)
python -m src.cli --demo bot
python -m src.cli --demo human2500 --technical
python -m src.cli --username BattleBornThe1st --max-games 5
python -m src.cli --chesscom Hikaru --time-control blitz --max-games 5
python -m src.cli --chesscom Hikaru --time-control blitz --stockfish-eval
python -m src.cli --pgn path/to/analyzed_game.pgn
```

Both the web app and CLI support three live input modes (**Lichess username lookup** for 1–10 recent analyzed games with `%eval`/`%clk`, **Chess.com username lookup** via the Published Data API with optional time-control filtering and optional local Stockfish `%eval` enrichment, and **paste/upload single- or multi-game PGN**) plus three one-click built-in sample demos reconstructed from the held-out test split (`src/v25_samples.py`).

## Chess.com Support, Out-of-Distribution Caveats & Elo Mapping

Chess.com lookups (`src/chesscom_client.py`) use `https://api.chess.com/pub/player/{username}/games/archives` and monthly endpoints with a clear `User-Agent`, `@st.cache_data(ttl=600)` caching in `app.py`, and friendly error handling for `404`, `429`, timeouts, and empty archives.

- **Missing `%eval` transparency (zero fabrication):** Most Chess.com PGN exports include `%clk` timestamps without `%eval` evaluations. Games lacking `%eval` are **never** filled with synthetic values — they are clearly marked **`Experimental / Limited (Clock-Only)`**, and accuracy/Maia cards explain that computer evaluations are absent. Enable optional local Stockfish enrichment (`--stockfish-eval` in CLI or the checkbox in `app.py`) when a Stockfish binary is installed locally. `packages.txt` keeps `stockfish` commented out by default so Streamlit Cloud builds stay fast and stable.
- **Piecewise, time-control-aware Elo mapping (`src/elo_mapping.py`):** Because v2.5 was trained strictly on Lichess games (Glicko-2), Chess.com ratings (Glicko-1) are mapped through a strictly increasing piecewise curve by live time control (`bullet`, `blitz`, `rapid`, `classical`) whose offset narrows toward parity above 2200 Elo. Every Chess.com lookup displays an explicit **`Experimental / Out-of-Distribution`** badge, `confidence_tier`, and raw → estimated Lichess rating. Optional hooks (`fit_user_elo_mapping`, `fit_user_domain_calibrator`) support user-supplied paired ratings or verified labeled games with group-aware splits — no fabricated BOT labels.
- **Jargon-free Tab 1 & Interactive Move Explorer:** Tab 1 keeps verdicts, signal cards, and move notes written for everyday chess players (no z-scores, entropy, lag-1 autocorr, log-odds, or calibration jargon). Clicking any standout turning point or move (`1. e4`, `1... d5`, etc.) updates the highlighted SVG board and plain-English move note. Technical stats, Elo-mapping details, sensitivity results, and benchmarks live in **Tab 2 (How It Works & Benchmarks)**.

### Elo-Mapping Sensitivity & Band-Invariance Check (Held-Out Test Split)

Evaluated on held-out `test` split (`eval_subset_v25.parquet`, `941` games / `1,880` player-games) against raw (`+0`) ratings without modifying the frozen v2.5 bundle (`models/v25_ipr_detector.joblib`):

| Scenario | Band Changes | Maia Band Changes | `cpl_*_z` Mean \|Δ\| | `inv_complexity_*_z` Mean \|Δ\| | Human FPR | 2500+ Human FPR | BOT Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw (+0)` | `0.0%` | `0.0%` | `0.000` | `0.000` | `0.53%` | `2.08%` | `80.54%` |
| `+100 Elo` | `15.7%` | `14.4%` | `0.042` | `0.063` | `0.53%` | `1.37%` | `80.54%` |
| `+200 Elo` | `34.5%` | `31.5%` | `0.095` | `0.126` | `0.47%` | `1.96%` | `79.46%` |
| `+300 Elo` | `52.8%` | `47.1%` | `0.150` | `0.185` | `0.47%` | `1.38%` | `76.76%` |
| **Piecewise Mapped (Chess.com→Lichess)** | **`32.1%`** | **`31.8%`** | **`0.092`** | **`0.115`** | **`0.47%`** | **`1.85%`** | **`78.38%`** |

A flat `+300 Elo` offset flips **52.8%** of bands and drops BOT recall by **3.8 percentage points** (`80.54% → 76.76%`), whereas the piecewise time-control-aware curve keeps human FPR at `0.47%` and limits band/feature drift.

## Streamlit Community Cloud Deployment Notes

- **`requirements.txt`** is intentionally lean and pinned to exact runtime versions (`streamlit`, `scikit-learn`, `xgboost`, `onnxruntime`, `chess`, `joblib`, `pandas`, `numpy`, `scipy`, `requests`, `pyarrow`, `pytest`) so `joblib` unpickling matches cleanly on Linux Cloud runners. Jupyter/notebook deps live in `requirements-dev.txt` (`-r requirements.txt`).
- **Model artifact:** [`.gitignore`](.gitignore) includes an exception (`!models/v25_ipr_detector.joblib`) so the 657 KB frozen v2.5 bundle can be committed directly, while `models/v2_ipr_detector.joblib`, `models/*.pkl`, `models/maia/`, and all `data/` files remain gitignored.
- **On-demand Maia ONNX weights:** On first run in a fresh Cloud container, `src/v25_inference.py` downloads CSSLab's official `maia-{1300,1500,1700,1900}.pb.gz` weights into `models/maia/`, converts them to `.onnx` via pure-NumPy/stdlib `scripts/convert_maia_pb_to_onnx.py`, and caches them inside `@st.cache_resource`. If offline or download fails, the app gracefully notes Maia is unavailable and continues scoring with Clock & Pacing + Accuracy vs. Rating Peers.
- **Lichess API politeness:** The app sets a clear `User-Agent`, caches lookups for 10 minutes via `@st.cache_data(ttl=600)`, and handles HTTP 429 rate limits, 404s, timeouts, and missing `%eval`/`%clk` annotations with plain-English messages.

Deploy by pointing Streamlit Community Cloud to **`app.py`** on your GitHub repository branch.

## Historical v1 Baseline (`notebooks/06_eval_and_test.ipynb`)

Our earlier v1 baseline (`MAX_GAMES = 25,000`, timing only, no `%eval`) achieved held-out test PR-AUC `0.7543` (`111.2×` lift vs. `0.0068` base rate), BOT precision `0.6104`, recall `0.7015`, and F1 `0.6528` at `t* = 0.8100`. Its key limitation — severe `%eval` BOT scarcity (`1` BOT game in val, `3` in test) — motivated the two-stage `%eval` dataset curation, Elo-normalized IPR/inverse-complexity features, Maia divergence, and damped multi-game rollup in v2.5.

## Repository Layout

```text
app.py                         # Jargon-free Tab 1 + interactive board; Tab 2 stats & benchmarks
packages.txt                   # Optional commented Cloud apt config (stockfish off by default)
src/chesscom_client.py         # Polite Chess.com PubAPI client & optional local Stockfish helper
src/elo_mapping.py             # Piecewise time-control Elo mapper, calibration hook & sensitivity
src/v25_inference.py           # Live Lichess/Chess.com/PGN ingestion, Maia loader & move lists
src/v25_explainer.py           # Plain-English verdicts, move notes & SVG board state selector
src/v25_samples.py             # 3 built-in held-out test-set sample PGN demos
src/cli.py                     # Minimal CLI (--username, --chesscom, --pgn, --demo)
src/v25_features.py            # v2.5 signature feature engineering & artifact export
src/v25_rollup.py              # Damped Bayesian log-odds multi-game account rollup
src/v2_features.py             # v2 timing + Elo-band IPR features
src/v2_robustness.py           # Source-confound audits & calibration helpers
src/fetch_eval_games.py        # Two-stage %eval dataset sourcing & bias audit
src/data_loader.py             # Streaming .pgn.zst reader
src/preprocessing.py           # Move-level extraction & game_id splitting
scripts/                       # Maia weight downloader & pure-NumPy .pb.gz -> .onnx converter
models/v25_ipr_detector.joblib # Frozen v2.5 bundle (committed via .gitignore exception)
notebooks/01–09                # EDA, ablations, v2 & v2.5 final evaluation (frozen)
tests/                         # pytest unit & integration tests
data/                          # Raw & processed datasets (strictly local, gitignored)
```

## Running Tests

```bash
pytest -v
```
