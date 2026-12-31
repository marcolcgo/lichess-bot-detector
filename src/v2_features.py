"""Reusable v2 two-signal (Timing Cadence + IPR Move Quality) feature engineering,
train-only Elo-band normalization, ablation modeling, evaluation, and reporting.

Key design guarantees:
- Strictly excludes game-format metadata (``base_sec``, ``inc_sec``, ``time_control_cat``).
- Never imputes missing ``%eval`` values (missing evals and CPL aggregates stay ``NaN``;
  ``XGBClassifier(tree_method="hist")`` routes missing values natively).
- Fits Elo-band IPR baselines strictly on the training split's human games so
  validation/test data and BOT outliers never leak into rating expectations.
- Aggregates strictly per ``(game_id, color)`` after dropping opening theory
  (``ply <= 10``), keeping game-level splits intact and enabling later rollups
  across multiple games per ``player_username``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
import xgboost as xgb

# Canonical Elo rating bands used across the project for conditioning and error slices.
ELO_BAND_ORDER: tuple[str, ...] = ("<1500", "1500-2000", "2000-2500", "2500+")

# Game-format metadata strictly excluded from v2 modeling to prevent format shortcuts.
FORMAT_METADATA_COLS: tuple[str, ...] = ("base_sec", "inc_sec", "time_control_cat")

# Fixed, chess-meaningful think-time bins (seconds) for Shannon entropy.
# Fixed edges require zero data fitting, so computing entropy never leaks across splits.
THINK_TIME_ENTROPY_BINS: tuple[float, ...] = (
    0.0,
    1.0,
    2.0,
    3.0,
    5.0,
    8.0,
    12.0,
    20.0,
    35.0,
    60.0,
    np.inf,
)

# Signal 1: pure behavioral timing cadence features (no format metadata, no raw Elo/length).
TIMING_FEATURES: tuple[str, ...] = (
    "think_time_mean",
    "think_time_std",
    "think_time_median",
    "think_time_max",
    "frac_moves_under_1s",
    "clock_pressure_shift",
    "has_pressure_data",
    "mean_time_ratio",
    "min_time_ratio",
    "frac_low_time",
    "think_time_entropy",
    "think_time_lag1_autocorr",
    "complexity_time_corr",
)

# Signal 2 (raw, pre-normalization): 6 overall post-opening CPL stats + 6 critical-position stats.
RAW_CPL_FEATURES: tuple[str, ...] = (
    "cpl_mean",
    "cpl_median",
    "cpl_std",
    "cpl_p90",
    "frac_cpl_le_10",
    "frac_blunder_200",
    "crit_cpl_mean",
    "crit_cpl_median",
    "crit_cpl_std",
    "crit_cpl_p90",
    "crit_frac_cpl_le_10",
    "crit_frac_blunder_200",
)

# Elo-normalized IPR surprise z-score column names produced by EloBandIPRNormalizer.
IPR_Z_FEATURES: tuple[str, ...] = tuple(f"{col}_z" for col in RAW_CPL_FEATURES)

# Full two-signal feature list used by the combined model.
COMBINED_FEATURES: tuple[str, ...] = TIMING_FEATURES + IPR_Z_FEATURES

# Timing metrics summarized in the human Elo-band reference for diagnostic reports.
TIMING_REF_COLS: tuple[str, ...] = (
    "think_time_entropy",
    "think_time_lag1_autocorr",
    "complexity_time_corr",
    "think_time_median",
    "think_time_std",
    "frac_moves_under_1s",
    "clock_pressure_shift",
)

# Default conservative XGBoost hyperparameters for player-game ablation (~3.5k train rows).
DEFAULT_XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 4,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "aucpr",
    "early_stopping_rounds": 30,
    "tree_method": "hist",
    "random_state": 42,
    "n_jobs": -1,
}


def annotate_move_eval_signals(
    moves_df: pd.DataFrame,
    cpl_cap_cp: float = 1000.0,
    critical_eval_pawns: float = 3.0,
) -> pd.DataFrame:
    """Add per-move CPL, previous-ply tension, eval swing, and critical-position flags.

    Important unit note: ``eval_cp`` in ``eval_subset.parquet`` is stored in **pawns**
    (e.g., ``0.15`` = 15 cp, mate capped at ``±100.0``), NOT centipawns. We multiply
    pawn differences by ``100.0`` to express CPL and swings in centipawns.

    Call this strictly *before* dropping opening plies (``ply <= 10``) so ``ply == 11``
    still has ``ply == 10`` and ``ply == 9`` evaluations available for its deltas.
    Missing ``eval_cp`` values are never imputed: missing inputs propagate as ``NaN``.
    """
    work = moves_df.sort_values(["game_id", "ply"]).reset_index(drop=True).copy()
    grouped = work.groupby("game_id", sort=False)

    # Shift inside each game so values never bleed across game boundaries.
    work["prev_eval"] = grouped["eval_cp"].shift(1)
    work["prev2_eval"] = grouped["eval_cp"].shift(2)

    # Lichess %eval is White-relative: White loses strength when eval drops;
    # Black loses strength when eval rises.
    raw_loss_pawns = np.where(
        work["is_white"] == 1,
        work["prev_eval"] - work["eval_cp"],
        work["eval_cp"] - work["prev_eval"],
    )
    valid_cpl = np.isfinite(raw_loss_pawns)
    # Clamp slight negative losses (eval noise / opponent blunder) to 0 and cap extreme mate swings.
    work["cpl_cp"] = np.where(valid_cpl, np.clip(raw_loss_pawns * 100.0, 0.0, cpl_cap_cp), np.nan)
    work["is_exact_10"] = np.where(valid_cpl, (work["cpl_cp"] <= 10.0).astype(float), np.nan)
    work["is_blunder_200"] = np.where(valid_cpl, (work["cpl_cp"] >= 200.0).astype(float), np.nan)

    # Board tension/surprise created by the opponent's just-played move (ply - 1 vs ply - 2).
    valid_prev_delta = np.isfinite(work["prev_eval"]) & np.isfinite(work["prev2_eval"])
    work["prev_eval_delta_cp"] = np.where(
        valid_prev_delta,
        np.clip(np.abs(work["prev_eval"] - work["prev2_eval"]) * 100.0, 0.0, cpl_cap_cp),
        np.nan,
    )

    # Signed White-relative eval swing in centipawns for human-readable move audits.
    work["eval_swing_cp"] = np.where(
        valid_cpl,
        (work["eval_cp"] - work["prev_eval"]) * 100.0,
        np.nan,
    )

    # Mark positions as critical BEFORE the player's move (|prev_eval| <= 300 cp)
    # so blunders made in sharp, non-decided positions are retained while garbage-time
    # moves in already-decided endgames are excluded.
    work["is_critical"] = work["prev_eval"].notna() & (work["prev_eval"].abs() <= critical_eval_pawns)
    return work


def compute_think_time_entropy(
    think_times: Sequence[float] | np.ndarray,
    bins: Sequence[float] = THINK_TIME_ENTROPY_BINS,
) -> float:
    """Compute Shannon entropy (in bits) of binned move think times.

    Lower entropy indicates repetitive, robotic pacing (think times concentrated in
    very few buckets); higher entropy indicates varied human thinking rhythm.
    """
    arr = np.asarray(think_times, dtype=float)
    valid = arr[np.isfinite(arr) & (arr >= 0.0)]
    if len(valid) == 0:
        return float("nan")
    counts, _ = np.histogram(valid, bins=bins)
    probs = counts[counts > 0] / counts.sum()
    return float(-np.sum(probs * np.log2(probs)))


def compute_lag1_autocorr(think_times: Sequence[float] | np.ndarray) -> float:
    """Compute lag-1 Pearson autocorrelation of consecutive post-opening think times.

    Returns ``NaN`` when fewer than 3 finite moves exist or either shifted slice has
    zero variance (constant pacing), avoiding division-by-zero / spurious values.
    """
    arr = np.asarray(think_times, dtype=float)
    valid = arr[np.isfinite(arr)]
    if len(valid) < 3:
        return float("nan")
    x, y = valid[:-1], valid[1:]
    if np.std(x) == 0.0 or np.std(y) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def compute_complexity_time_corr(
    prev_eval_deltas: Sequence[float] | np.ndarray,
    think_times: Sequence[float] | np.ndarray,
) -> float:
    """Compute Spearman correlation between previous-ply ``|eval_delta|`` and think time.

    Captures whether a player actually slows down when board tension jumps.
    Spearman rank correlation handles skewed chess think times and eval outliers cleanly.
    """
    dx = np.asarray(prev_eval_deltas, dtype=float)
    tt = np.asarray(think_times, dtype=float)
    mask = np.isfinite(dx) & np.isfinite(tt)
    x, y = dx[mask], tt[mask]
    # Guard against constant inputs BEFORE calling spearmanr to prevent ConstantInputWarning.
    if len(x) < 3 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def _nan_percentile(series: pd.Series, q: float) -> float:
    """Compute percentile while ignoring NaNs; return NaN if all entries are missing."""
    vals = series.to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return float("nan")
    return float(np.percentile(vals, q))


def _derive_elo_band(elo: float) -> str:
    """Fallback Elo-band mapper used only when an input DataFrame lacks ``elo_band``."""
    if not np.isfinite(elo):
        return "unknown"
    if elo < 1500:
        return "<1500"
    if elo < 2000:
        return "1500-2000"
    if elo < 2500:
        return "2000-2500"
    return "2500+"


def aggregate_v2_player_games(
    moves_split_df: pd.DataFrame,
    min_ply: int = 11,
    cpl_cap_cp: float = 1000.0,
    critical_eval_pawns: float = 3.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate one split's move rows into v2 ``(game_id, color)`` player-game features.

    All computations stay strictly inside each ``(game_id, color)`` group, so running
    this independently on train / val / test introduces zero cross-split leakage.
    Game-format metadata (``base_sec``, ``inc_sec``, ``time_control_cat``) is excluded.

    Returns ``(pg_df, post_open_moves_df)`` where ``post_open_moves_df`` retains
    annotated move-level rows (``ply >= min_ply``) for diagnostic move auditing.
    """
    # Compute CPL and previous-ply eval deltas BEFORE dropping opening theory.
    annotated = annotate_move_eval_signals(
        moves_split_df,
        cpl_cap_cp=cpl_cap_cp,
        critical_eval_pawns=critical_eval_pawns,
    )

    post = annotated[annotated["ply"] >= min_ply].copy()
    post["color"] = np.where(post["is_white"] == 1, "white", "black")
    if "elo_band" not in post.columns:
        post["elo_band"] = post["player_elo"].map(_derive_elo_band)

    # Vectorized per-move helper columns for fast pandas aggregation.
    valid_tt = post["think_time_sec"].notna()
    post["tt_under_1s"] = np.where(valid_tt, (post["think_time_sec"] < 1.0).astype(float), np.nan)
    has_ratio = post["time_ratio"].notna() & valid_tt
    post["tt_pressure"] = np.where(
        has_ratio & (post["time_ratio"] < 0.25), post["think_time_sec"], np.nan
    )
    post["tt_normal"] = np.where(
        has_ratio & (post["time_ratio"] >= 0.25), post["think_time_sec"], np.nan
    )

    # Base aggregation specification (metadata + v1 timing + overall CPL).
    agg_spec: dict[str, tuple[str, Any]] = {
        "is_bot": ("is_bot", "max"),
        "is_white": ("is_white", "first"),
        "player_elo": ("player_elo", "first"),
        "opponent_elo": ("opponent_elo", "first"),
        "elo_diff": ("elo_diff", "first"),
        "elo_band": ("elo_band", "first"),
        "n_moves_post_open": ("ply", "size"),
        "n_eval_moves": ("cpl_cp", lambda s: int(s.notna().sum())),
        "n_crit_moves": ("is_critical", lambda s: int(s.sum())),
        # Signal 1: v1 timing cadence summaries.
        "think_time_mean": ("think_time_sec", "mean"),
        "think_time_std": ("think_time_sec", "std"),
        "think_time_median": ("think_time_sec", "median"),
        "think_time_max": ("think_time_sec", "max"),
        "frac_moves_under_1s": ("tt_under_1s", "mean"),
        "tt_pressure_mean": ("tt_pressure", "mean"),
        "tt_normal_mean": ("tt_normal", "mean"),
        "mean_time_ratio": ("time_ratio", "mean"),
        "min_time_ratio": ("time_ratio", "min"),
        "frac_low_time": ("is_low_time", "mean"),
        # Signal 2: overall post-opening CPL consistency (NaNs preserved, never imputed).
        "cpl_mean": ("cpl_cp", "mean"),
        "cpl_median": ("cpl_cp", "median"),
        "cpl_std": ("cpl_cp", "std"),
        "cpl_p90": ("cpl_cp", lambda s: _nan_percentile(s, 90.0)),
        "frac_cpl_le_10": ("is_exact_10", "mean"),
        "frac_blunder_200": ("is_blunder_200", "mean"),
    }
    for optional_col in ("player_username", "split", "source"):
        if optional_col in post.columns:
            agg_spec[optional_col] = (optional_col, "first")

    grouped = post.groupby(["game_id", "color"], sort=False)
    pg_df = grouped.agg(**agg_spec).reset_index()

    # Clock-pressure shift: negative = speeds up when low on clock; ~0 = constant cadence.
    pg_df["clock_pressure_shift"] = pg_df["tt_pressure_mean"] - pg_df["tt_normal_mean"]
    pg_df["has_pressure_data"] = pg_df["clock_pressure_shift"].notna().astype(int)
    pg_df = pg_df.drop(columns=["tt_pressure_mean", "tt_normal_mean"])

    # Compute sequential cadence metrics strictly in chronological ply order per player-game.
    seq_rows: list[dict[str, Any]] = []
    for (gid, color), grp in grouped:
        tt = grp["think_time_sec"].to_numpy(dtype=float)
        dx = grp["prev_eval_delta_cp"].to_numpy(dtype=float)
        seq_rows.append(
            {
                "game_id": gid,
                "color": color,
                "think_time_entropy": compute_think_time_entropy(tt),
                "think_time_lag1_autocorr": compute_lag1_autocorr(tt),
                "complexity_time_corr": compute_complexity_time_corr(dx, tt),
            }
        )
    seq_df = pd.DataFrame(seq_rows)
    pg_df = pg_df.merge(seq_df, on=["game_id", "color"], how="left")

    # Signal 2 (critical positions only: |prev_eval| <= critical_eval_pawns).
    # Player-games with zero critical moves intentionally keep NaN (no imputation).
    crit_post = post[post["is_critical"] & post["cpl_cp"].notna()]
    if not crit_post.empty:
        crit_agg = (
            crit_post.groupby(["game_id", "color"], sort=False)
            .agg(
                crit_cpl_mean=("cpl_cp", "mean"),
                crit_cpl_median=("cpl_cp", "median"),
                crit_cpl_std=("cpl_cp", "std"),
                crit_cpl_p90=("cpl_cp", lambda s: _nan_percentile(s, 90.0)),
                crit_frac_cpl_le_10=("is_exact_10", "mean"),
                crit_frac_blunder_200=("is_blunder_200", "mean"),
            )
            .reset_index()
        )
        pg_df = pg_df.merge(crit_agg, on=["game_id", "color"], how="left")
    else:
        for col in (
            "crit_cpl_mean",
            "crit_cpl_median",
            "crit_cpl_std",
            "crit_cpl_p90",
            "crit_frac_cpl_le_10",
            "crit_frac_blunder_200",
        ):
            pg_df[col] = np.nan

    # Guardrail: confirm no raw format metadata leaked into the aggregated table.
    leaked_fmt = set(FORMAT_METADATA_COLS) & set(pg_df.columns)
    if leaked_fmt:
        raise AssertionError(f"Format metadata must not appear in v2 features: {leaked_fmt}")

    # Drop temporary vectorized helper columns from the move audit table.
    post_clean = post.drop(columns=["tt_under_1s", "tt_pressure", "tt_normal"])
    return pg_df, post_clean


class EloBandIPRNormalizer(BaseEstimator, TransformerMixin):
    """Fit Elo-band CPL expectations on train (human-only by default) and emit z-scores.

    Produces an IPR-style surprise index: how many standard deviations above or below
    the rating-band human baseline a player-game performed. Missing values stay ``NaN``
    so missing ``%eval`` data is never imputed.
    """

    def __init__(
        self,
        cols: Sequence[str] = RAW_CPL_FEATURES,
        elo_band_col: str = "elo_band",
        human_only: bool = True,
        min_std: float = 1e-6,
        suffix: str = "_z",
    ) -> None:
        self.cols = tuple(cols)
        self.elo_band_col = elo_band_col
        self.human_only = human_only
        self.min_std = min_std
        self.suffix = suffix

    def fit(self, X: pd.DataFrame, y: Sequence[int] | np.ndarray | None = None) -> EloBandIPRNormalizer:
        """Compute per-band mean, std (ddof=1), median, and count strictly on train."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("EloBandIPRNormalizer requires a pandas DataFrame.")

        # Restrict baseline to human games (y == 0) so BOT games in train don't skew expectations.
        if self.human_only and y is not None:
            ref = X.loc[np.asarray(y) == 0].copy()
        else:
            ref = X.copy()

        if ref.empty:
            raise ValueError("Reference slice for EloBandIPRNormalizer is empty.")

        self.global_stats_: dict[str, dict[str, float]] = {}
        for col in self.cols:
            vals = ref[col].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) >= 2:
                std_val = float(np.std(vals, ddof=1))
                mean_val = float(np.mean(vals))
                med_val = float(np.median(vals))
            elif len(vals) == 1:
                std_val = 1.0
                mean_val = float(vals[0])
                med_val = float(vals[0])
            else:
                std_val = 1.0
                mean_val = 0.0
                med_val = float("nan")
            self.global_stats_[col] = {
                "mean": mean_val,
                "std": std_val if std_val >= self.min_std else 1.0,
                "median": med_val,
                "count": float(len(vals)),
            }

        self.band_stats_: dict[str, dict[str, dict[str, float]]] = {}
        for band, grp in ref.groupby(self.elo_band_col, sort=False):
            band_key = str(band)
            self.band_stats_[band_key] = {}
            for col in self.cols:
                vals = grp[col].to_numpy(dtype=float)
                vals = vals[np.isfinite(vals)]
                # Fall back to global stats if a band has too few rows or near-zero variance.
                if len(vals) >= 2:
                    std_val = float(np.std(vals, ddof=1))
                    if std_val >= self.min_std:
                        self.band_stats_[band_key][col] = {
                            "mean": float(np.mean(vals)),
                            "std": std_val,
                            "median": float(np.median(vals)),
                            "count": float(len(vals)),
                        }
                        continue
                self.band_stats_[band_key][col] = dict(self.global_stats_[col])

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform raw CPL metrics into Elo-band z-scores while preserving NaNs."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("EloBandIPRNormalizer requires a pandas DataFrame.")
        if not hasattr(self, "band_stats_"):
            raise RuntimeError("Call fit() before transform().")

        bands = X[self.elo_band_col].astype(str)
        out: dict[str, np.ndarray] = {}
        for col in self.cols:
            raw_vals = X[col].to_numpy(dtype=float)
            g_mean = self.global_stats_[col]["mean"]
            g_std = self.global_stats_[col]["std"]
            mean_arr = np.array(
                [self.band_stats_.get(b, {}).get(col, {}).get("mean", g_mean) for b in bands],
                dtype=float,
            )
            std_arr = np.array(
                [self.band_stats_.get(b, {}).get(col, {}).get("std", g_std) for b in bands],
                dtype=float,
            )
            # NaNs stay NaN; finite values become (x - band_mean) / band_std.
            z_vals = np.where(np.isfinite(raw_vals), (raw_vals - mean_arr) / std_arr, np.nan)
            out[f"{col}{self.suffix}"] = z_vals

        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return output z-score feature names for sklearn Pipeline compatibility."""
        return np.array([f"{col}{self.suffix}" for col in self.cols], dtype=object)

    def summary_table(self, cols: Sequence[str] | None = None) -> pd.DataFrame:
        """Return a tidy table of learned train human Elo-band reference statistics."""
        target_cols = list(cols) if cols is not None else list(self.cols)
        rows: list[dict[str, Any]] = []
        ordered_bands = [b for b in ELO_BAND_ORDER if b in self.band_stats_] + sorted(
            set(self.band_stats_) - set(ELO_BAND_ORDER)
        )
        for band in ordered_bands:
            for col in target_cols:
                st = self.band_stats_[band][col]
                rows.append(
                    {
                        "elo_band": band,
                        "metric": col,
                        "mean": round(st["mean"], 4),
                        "std": round(st["std"], 4),
                        "median": round(st["median"], 4),
                        "n_human": int(st["count"]),
                    }
                )
        return pd.DataFrame(rows)


def build_v2_preprocessor(mode: str) -> ColumnTransformer:
    """Build a leakage-safe ``ColumnTransformer`` for one ablation mode.

    Modes:
    - ``"timing"``: Signal 1 timing cadence features only (passthrough, NaNs untouched).
    - ``"ipr"``: Signal 2 Elo-normalized IPR z-scores only (train-only human baseline).
    - ``"combined"``: Signal 1 + Signal 2 combined.
    """
    if mode not in {"timing", "ipr", "combined"}:
        raise ValueError(f"Unsupported mode={mode!r}; expected 'timing', 'ipr', or 'combined'.")

    transformers: list[tuple[str, Any, list[str]]] = []
    if mode in {"timing", "combined"}:
        transformers.append(("timing", "passthrough", list(TIMING_FEATURES)))
    if mode in {"ipr", "combined"}:
        ipr_tf = EloBandIPRNormalizer(
            cols=RAW_CPL_FEATURES,
            elo_band_col="elo_band",
            human_only=True,
        )
        transformers.append(("ipr", ipr_tf, ["elo_band"] + list(RAW_CPL_FEATURES)))

    ct = ColumnTransformer(transformers=transformers, verbose_feature_names_out=False)
    # Keep pandas DataFrame output so feature names remain attached inside XGBoost.
    ct.set_output(transform="pandas")
    return ct


def fit_v2_ablation_model(
    train_pg_df: pd.DataFrame,
    val_pg_df: pd.DataFrame,
    mode: str,
    label: str,
    target_col: str = "is_bot",
    xgb_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit one controlled v2 ablation ``XGBClassifier`` with train-only preprocessing.

    ``early_stopping_rounds`` monitors validation PR-AUC; the held-out test set is
    never touched inside this function.
    """
    y_train = train_pg_df[target_col].to_numpy(dtype=int)
    y_val = val_pg_df[target_col].to_numpy(dtype=int)

    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = n_neg / n_pos

    # Fit preprocessor ONLY on train_pg_df (passes y_train so IPR baseline uses human rows).
    preprocessor = build_v2_preprocessor(mode)
    X_train_t = preprocessor.fit_transform(train_pg_df, y_train)
    X_val_t = preprocessor.transform(val_pg_df)
    feature_names = list(X_train_t.columns)

    params = dict(DEFAULT_XGB_PARAMS)
    if xgb_params:
        params.update(xgb_params)
    params["scale_pos_weight"] = scale_pos_weight

    clf = xgb.XGBClassifier(**params)
    clf.fit(
        X_train_t,
        y_train,
        eval_set=[(X_val_t, y_val)],
        verbose=False,
    )

    # Wrap fitted preprocessor + classifier into a single Pipeline for clean inference.
    pipeline = Pipeline([("preprocess", preprocessor), ("clf", clf)])
    val_prob = pipeline.predict_proba(val_pg_df)[:, 1]
    val_pr_auc = float(average_precision_score(y_val, val_prob))
    val_base_rate = float(y_val.mean())
    val_lift = val_pr_auc / val_base_rate if val_base_rate > 0 else float("nan")

    return {
        "label": label,
        "mode": mode,
        "pipeline": pipeline,
        "preprocessor": preprocessor,
        "model": clf,
        "feature_names": feature_names,
        "val_prob": val_prob,
        "val_pr_auc": val_pr_auc,
        "val_base_rate": val_base_rate,
        "val_lift": val_lift,
        "best_iteration": int(clf.best_iteration),
        "scale_pos_weight": float(scale_pos_weight),
    }


def compute_calibration_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    n_bins: int = 10,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Compute Brier score, Expected Calibration Error (ECE), and reliability bins."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    brier = float(brier_score_loss(yt, yp))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(yp, edges, right=True) - 1, 0, n_bins - 1)
    rows: list[dict[str, Any]] = []
    ece = 0.0
    n_total = len(yt)
    for b in range(n_bins):
        mask = bin_ids == b
        count = int(mask.sum())
        if count == 0:
            continue
        mean_pred = float(yp[mask].mean())
        obs_rate = float(yt[mask].mean())
        abs_gap = abs(mean_pred - obs_rate)
        ece += (count / n_total) * abs_gap
        rows.append(
            {
                "bin": f"[{edges[b]:.1f}, {edges[b + 1]:.1f}]",
                "count": count,
                "mean_pred": round(mean_pred, 4),
                "obs_bot_rate": round(obs_rate, 4),
                "abs_gap": round(abs_gap, 4),
            }
        )

    summary = {
        "brier": brier,
        "ece": float(ece),
        "mean_pred": float(yp.mean()),
        "base_rate": float(yt.mean()),
    }
    return summary, pd.DataFrame(rows)


def elo_band_error_slices(
    eval_df: pd.DataFrame,
    y_pred: Sequence[int] | np.ndarray,
    model_label: str,
    elo_band_col: str = "elo_band",
    target_col: str = "is_bot",
) -> pd.DataFrame:
    """Compute per-Elo-band human FPR, BOT precision, recall, and F1 error slices."""
    yp = np.asarray(y_pred, dtype=int)
    rows: list[dict[str, Any]] = []
    for band in ELO_BAND_ORDER:
        mask = (eval_df[elo_band_col].astype(str) == band).to_numpy()
        if not mask.any():
            continue
        yt_b = eval_df.loc[mask, target_col].to_numpy(dtype=int)
        yp_b = yp[mask]
        n_human = int((yt_b == 0).sum())
        fp = int(((yp_b == 1) & (yt_b == 0)).sum())
        rows.append(
            {
                "model": model_label,
                "elo_band": band,
                "rows": int(mask.sum()),
                "true_bot": int((yt_b == 1).sum()),
                "pred_bot": int((yp_b == 1).sum()),
                "human_fp": fp,
                "human_fpr": round(fp / n_human, 4) if n_human > 0 else 0.0,
                "precision": round(float(precision_score(yt_b, yp_b, zero_division=0)), 4),
                "recall": round(float(recall_score(yt_b, yp_b, zero_division=0)), 4),
                "f1": round(float(f1_score(yt_b, yp_b, zero_division=0)), 4),
            }
        )
    return pd.DataFrame(rows)


def gain_importance_table(
    model: xgb.XGBClassifier,
    feature_names: Sequence[str],
    top_n: int = 25,
) -> pd.DataFrame:
    """Diagnostic gain importance table (NOT proof of causality).

    Handles both explicit column-name keys (when fit on a pandas DataFrame) and
    positional ``f{idx}`` keys (when fit on a NumPy array).
    """
    gain_scores = model.get_booster().get_score(importance_type="gain")
    rows: list[dict[str, Any]] = []
    for idx, fname in enumerate(feature_names):
        val = gain_scores.get(fname, gain_scores.get(f"f{idx}", 0.0))
        rows.append({"feature": fname, "gain": float(val)})
    imp_df = pd.DataFrame(rows).sort_values("gain", ascending=False).reset_index(drop=True)
    total = float(imp_df["gain"].sum())
    imp_df["gain_share_pct"] = (100.0 * imp_df["gain"] / total).round(2) if total > 0 else 0.0
    imp_df["gain"] = imp_df["gain"].round(2)
    return imp_df.head(top_n)


def tune_low_fpr_threshold(
    val_pg_df: pd.DataFrame,
    val_prob: Sequence[float] | np.ndarray,
    target_2500_fpr: float = 0.01,
    elo_band_col: str = "elo_band",
    target_col: str = "is_bot",
) -> tuple[float, pd.DataFrame]:
    """Tune decision threshold strictly on validation targeting <= target_2500_fpr.

    Selects the feasible threshold maximizing 2500+ recall, breaking ties by overall
    BOT F1 and then the lowest threshold (to retain sensitivity).
    """
    y_val = val_pg_df[target_col].to_numpy(dtype=int)
    probs = np.asarray(val_prob, dtype=float)
    mask_2500 = (val_pg_df[elo_band_col].astype(str) == "2500+").to_numpy()
    y_2500 = y_val[mask_2500]
    n_human_2500 = int((y_2500 == 0).sum())

    cand_thresholds = np.unique(
        np.concatenate([np.linspace(0.50, 0.99, 50), probs[mask_2500]])
    )
    cand_thresholds.sort()

    rows: list[dict[str, float]] = []
    for thr in cand_thresholds:
        pred_all = (probs >= thr).astype(int)
        pred_2500 = pred_all[mask_2500]
        fp_2500 = int(((pred_2500 == 1) & (y_2500 == 0)).sum())
        fpr_2500 = fp_2500 / n_human_2500 if n_human_2500 > 0 else 0.0
        rows.append(
            {
                "threshold": float(thr),
                "val_2500_fp": float(fp_2500),
                "val_2500_fpr": float(fpr_2500),
                "val_2500_prec": float(precision_score(y_2500, pred_2500, zero_division=0)),
                "val_2500_rec": float(recall_score(y_2500, pred_2500, zero_division=0)),
                "val_all_prec": float(precision_score(y_val, pred_all, zero_division=0)),
                "val_all_rec": float(recall_score(y_val, pred_all, zero_division=0)),
                "val_all_f1": float(f1_score(y_val, pred_all, zero_division=0)),
            }
        )

    sweep_df = pd.DataFrame(rows)
    feasible = sweep_df[sweep_df["val_2500_fpr"] <= target_2500_fpr]
    if feasible.empty:
        best_thr = float(sweep_df["threshold"].max())
    else:
        best_row = feasible.sort_values(
            ["val_2500_rec", "val_all_f1", "threshold"],
            ascending=[False, False, True],
        ).iloc[0]
        best_thr = float(best_row["threshold"])
    return best_thr, sweep_df


def rollup_scores_by_username(
    pg_scored_df: pd.DataFrame,
    score_col: str = "bot_score",
    username_col: str = "player_username",
    threshold: float | None = None,
) -> pd.DataFrame:
    """Roll up per-game screening scores across multiple games per username.

    No single game is conclusive; this aggregation supports downstream account-level
    triage by summarizing how consistently an account scores above screening cutoffs.
    """
    if username_col not in pg_scored_df.columns:
        raise ValueError(f"Column {username_col!r} is required for username rollup.")

    work = pg_scored_df.copy()
    if threshold is not None:
        work["_is_flagged"] = (work[score_col] >= threshold).astype(int)

    def _mode_band(s: pd.Series) -> str:
        modes = s.mode()
        return str(modes.iloc[0]) if not modes.empty else "unknown"

    agg_spec: dict[str, tuple[str, Any]] = {
        "n_games": (score_col, "size"),
        "mean_score": (score_col, "mean"),
        "median_score": (score_col, "median"),
        "max_score": (score_col, "max"),
    }
    if "is_bot" in work.columns:
        agg_spec["true_is_bot"] = ("is_bot", "max")
    if "elo_band" in work.columns:
        agg_spec["primary_elo_band"] = ("elo_band", _mode_band)
    if threshold is not None:
        agg_spec["n_flagged"] = ("_is_flagged", "sum")
        agg_spec["flagged_rate"] = ("_is_flagged", "mean")

    out = work.groupby(username_col, as_index=False).agg(**agg_spec)
    return out.sort_values(["mean_score", "n_games"], ascending=[False, False]).reset_index(drop=True)


def fit_human_timing_reference(
    train_pg_df: pd.DataFrame,
    cols: Sequence[str] = TIMING_REF_COLS,
    elo_band_col: str = "elo_band",
    target_col: str = "is_bot",
) -> dict[str, dict[str, float]]:
    """Compute train-only human Elo-band medians for timing readout comparisons."""
    humans = train_pg_df[train_pg_df[target_col] == 0]
    ref: dict[str, dict[str, float]] = {}

    global_meds: dict[str, float] = {}
    for col in cols:
        vals = humans[col].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        global_meds[col] = float(np.median(vals)) if len(vals) > 0 else float("nan")
    ref["__global__"] = global_meds

    for band, grp in humans.groupby(elo_band_col, sort=False):
        b_meds: dict[str, float] = {}
        for col in cols:
            vals = grp[col].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            b_meds[col] = float(np.median(vals)) if len(vals) > 0 else global_meds[col]
        ref[str(band)] = b_meds

    return ref


def select_anomalous_moves(
    player_moves_df: pd.DataFrame,
    top_k: int = 3,
) -> pd.DataFrame:
    """Rank a single player-game's post-opening moves by interpretable anomaly score.

    Highlights two complementary patterns for human auditing:
    1. Sharp complications solved with near-zero CPL (especially when critical or fast).
    2. Large evaluation swings or blunders (``cpl_cp >= 200`` or ``|eval_swing_cp| >= 300``).
    """
    work = player_moves_df.copy()
    if "ply" in work.columns:
        work = work[work["ply"] > 10].copy()
    if work.empty:
        return work

    delta = work["prev_eval_delta_cp"].fillna(0.0).clip(0.0, 1000.0)
    cpl = work["cpl_cp"].fillna(np.nan)
    swing_abs = work["eval_swing_cp"].abs().fillna(0.0).clip(0.0, 1000.0)
    tt = work["think_time_sec"].fillna(np.nan)
    is_crit = work["is_critical"].fillna(False).astype(bool)

    # Accuracy component: sharp tension solved cleanly scores high.
    accuracy_factor = np.where(np.isfinite(cpl), np.clip(1.0 - cpl / 100.0, 0.0, 1.0), 0.0)
    crit_mult = np.where(is_crit, 1.35, 1.0)
    fast_bonus = np.where(np.isfinite(tt) & (tt <= 2.0), 1.25, 1.0)
    sharp_precision_score = (delta / 100.0) * accuracy_factor * crit_mult * fast_bonus

    # Big-swing component: catches dramatic blunders or mate swings for false-positive audits.
    swing_score = np.where(
        (cpl.fillna(0.0) >= 200.0) | (swing_abs >= 300.0),
        np.maximum(cpl.fillna(0.0), swing_abs) / 150.0,
        0.0,
    )

    anomaly_score = np.maximum(sharp_precision_score, swing_score)
    reasons: list[str] = []
    for d, c, sw, t_val, cr, sp_s, sw_s in zip(
        delta, cpl, swing_abs, tt, is_crit, sharp_precision_score, swing_score
    ):
        if sw_s >= sp_s and sw_s > 0.0:
            if np.isfinite(c) and c >= 200.0:
                reasons.append("major blunder (>=200 cp loss)")
            else:
                reasons.append("major eval swing (>=300 cp)")
        elif np.isfinite(c) and c <= 10.0 and cr and np.isfinite(t_val) and t_val <= 2.0:
            reasons.append("fast exact move in critical position")
        elif np.isfinite(c) and c <= 15.0 and d >= 50.0:
            reasons.append("sharp complication solved accurately")
        elif np.isfinite(c) and c <= 10.0 and cr:
            reasons.append("near-exact move in critical position")
        elif np.isfinite(t_val) and t_val <= 1.0:
            reasons.append("very fast post-opening move")
        else:
            reasons.append("notable eval tension / pacing shift")

    work["anomaly_score"] = np.round(anomaly_score, 3)
    work["anomaly_reason"] = reasons
    return work.sort_values(["anomaly_score", "ply"], ascending=[False, True]).head(top_k).reset_index(drop=True)


def _fmt_num(val: float, fmt: str = ".2f", suffix: str = "") -> str:
    """Format finite numbers cleanly and render NaNs explicitly as 'n/a'."""
    if val is None or not np.isfinite(float(val)):
        return "n/a"
    return f"{float(val):{fmt}}{suffix}"


def format_game_report(
    pg_row: pd.Series | dict[str, Any],
    moves_df: pd.DataFrame,
    score: float,
    threshold: float,
    ipr_normalizer: EloBandIPRNormalizer,
    timing_ref: dict[str, dict[str, float]],
    top_k_moves: int = 3,
) -> str:
    """Render a human-readable diagnostic breakdown for one ``(game_id, color)`` player-game.

    Shows the screening score vs. threshold, Signal 1 timing cadence compared to the
    train human Elo-band median, Signal 2 overall & critical CPL z-scores compared
    to rating expectation, and the top ``top_k_moves`` anomalous post-opening moves.
    """
    row = pd.Series(pg_row) if not isinstance(pg_row, pd.Series) else pg_row
    game_id = str(row["game_id"])
    color = str(row["color"])
    band = str(row.get("elo_band", "unknown"))
    username = str(row.get("player_username", "unknown"))
    elo = row.get("player_elo", float("nan"))
    n_post = int(row.get("n_moves_post_open", 0))
    n_crit = int(row.get("n_crit_moves", 0))
    true_label = row.get("is_bot", None)
    status = "FLAGGED FOR REVIEW" if score >= threshold else "BELOW THRESHOLD"

    lines: list[str] = [
        "=" * 78,
        f"PLAYER-GAME DIAGNOSTIC REPORT | {game_id} ({color})",
        "=" * 78,
        f"Account        : {username} | Elo: {_fmt_num(elo, '.0f')} ({band})",
        f"Post-open moves: {n_post} total (ply > 10) | {n_crit} critical (|eval| <= 300 cp)",
        f"Screening score: {score:.4f} vs. threshold {threshold:.4f}  -->  [{status}]",
    ]
    if true_label is not None and np.isfinite(float(true_label)):
        label_str = "BOT (1)" if int(true_label) == 1 else "Human (0)"
        lines.append(f"Ground truth   : {label_str}")
    lines.append(
        "Note           : Single-game score is a screening signal only (not conclusive)."
    )

    # Signal 1: Timing cadence vs. train human Elo-band median.
    b_tref = timing_ref.get(band, timing_ref.get("__global__", {}))
    lines.extend(["", "Signal 1 — Behavioral Timing Cadence (vs. train human Elo-band median)", "-" * 78])
    for metric, label, fmt in (
        ("think_time_entropy", "Think-time entropy (bits)", ".2f"),
        ("think_time_lag1_autocorr", "Lag-1 autocorrelation", ".3f"),
        ("complexity_time_corr", "Complexity-time corr (rho)", ".3f"),
        ("think_time_median", "Median think time (s)", ".1f"),
        ("frac_moves_under_1s", "Fraction < 1s", ".3f"),
        ("clock_pressure_shift", "Clock-pressure shift (s)", "+.2f"),
    ):
        val = row.get(metric, float("nan"))
        ref_val = b_tref.get(metric, float("nan"))
        lines.append(
            f"  {label:<28}: {_fmt_num(val, fmt):>8}   (human {band} med: {_fmt_num(ref_val, fmt):>8})"
        )

    # Signal 2: IPR-inspired move quality z-scores vs. train human Elo-band expectation.
    band_ipr = ipr_normalizer.band_stats_.get(band, ipr_normalizer.global_stats_)
    z_df = ipr_normalizer.transform(row.to_frame().T)
    z_row = z_df.iloc[0]

    crit_z = z_row.get("crit_cpl_mean_z", float("nan"))
    if np.isfinite(crit_z):
        # Negative CPL z-score means lower centipawn loss = stronger play than expected.
        direction = "stronger (lower CPL)" if crit_z < 0 else "weaker (higher CPL)"
        headline = f"  IPR Surprise (crit CPL mean): {crit_z:+.2f} SD  [{direction} than {band} humans]"
    else:
        headline = "  IPR Surprise (crit CPL mean): n/a (no finite critical-position evals)"

    lines.extend(["", "Signal 2 — IPR-Inspired Move Quality (vs. train human Elo-band expectation)", "-" * 78, headline])
    for metric, label, fmt in (
        ("cpl_mean", "Overall CPL mean (cp)", ".1f"),
        ("cpl_median", "Overall CPL median (cp)", ".1f"),
        ("frac_cpl_le_10", "Overall near-exact (<=10cp)", ".3f"),
        ("frac_blunder_200", "Overall blunder (>=200cp)", ".3f"),
        ("crit_cpl_mean", "Critical CPL mean (cp)", ".1f"),
        ("crit_cpl_median", "Critical CPL median (cp)", ".1f"),
        ("crit_frac_cpl_le_10", "Critical near-exact (<=10cp)", ".3f"),
        ("crit_frac_blunder_200", "Critical blunder (>=200cp)", ".3f"),
    ):
        val = row.get(metric, float("nan"))
        z_val = z_row.get(f"{metric}_z", float("nan"))
        st = band_ipr[metric]
        lines.append(
            f"  {label:<28}: {_fmt_num(val, fmt):>8}  z={_fmt_num(z_val, '+.2f'):>6}   "
            f"(human {band}: {_fmt_num(st['mean'], fmt)} +/- {_fmt_num(st['std'], fmt)})"
        )

    # Filter moves_df to this exact (game_id, color) and ensure eval signals are annotated.
    mv = moves_df[moves_df["game_id"] == game_id].copy()
    if "color" in mv.columns:
        mv = mv[mv["color"] == color].copy()
    else:
        is_w = 1 if color == "white" else 0
        mv = mv[mv["is_white"] == is_w].copy()
    if "cpl_cp" not in mv.columns or "prev_eval_delta_cp" not in mv.columns:
        full_game = moves_df[moves_df["game_id"] == game_id].copy()
        annotated_game = annotate_move_eval_signals(full_game)
        is_w = 1 if color == "white" else 0
        mv = annotated_game[annotated_game["is_white"] == is_w].copy()

    top_moves = select_anomalous_moves(mv, top_k=top_k_moves)
    lines.extend(["", f"Top {top_k_moves} Most Anomalous Post-Opening Moves (ply > 10)", "-" * 78])
    if top_moves.empty:
        lines.append("  No post-opening moves available.")
    else:
        for idx, m in top_moves.iterrows():
            ply = int(m["ply"])
            move_no = (ply + 1) // 2
            side_dot = "." if int(m["is_white"]) == 1 else "..."
            prev_ev = m.get("prev_eval", float("nan"))
            curr_ev = m.get("eval_cp", float("nan"))
            swing = m.get("eval_swing_cp", float("nan"))
            prev_d = m.get("prev_eval_delta_cp", float("nan"))
            cpl = m.get("cpl_cp", float("nan"))
            tt = m.get("think_time_sec", float("nan"))
            crit_tag = "CRIT" if bool(m.get("is_critical", False)) else "    "
            lines.append(
                f"  #{idx + 1} ply {ply:>3} ({move_no}{side_dot}) [{crit_tag}] | "
                f"eval {_fmt_num(prev_ev, '+.2f')} -> {_fmt_num(curr_ev, '+.2f')} "
                f"(swing {_fmt_num(swing, '+.0f')} cp) | "
                f"CPL {_fmt_num(cpl, '.0f')} cp | "
                f"t={_fmt_num(tt, '.1f')}s | "
                f"prev |dEval| {_fmt_num(prev_d, '.0f')} cp"
            )
            lines.append(f"      reason: {m['anomaly_reason']}")

    lines.append("=" * 78)
    return "\n".join(lines)
