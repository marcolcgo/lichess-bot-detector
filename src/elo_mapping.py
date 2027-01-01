"""Piecewise, time-control-aware Chess.com -> Lichess Elo mapping, optional
user-supplied calibration hooks, and offset-sensitivity evaluation.

Domain framing (why not a single flat offset?):
    Chess.com (Glicko-1, lower starting pool rating) and Lichess (Glicko-2,
    1500 starting pool rating) differ systematically by BOTH rating level and
    time control. The gap is largest for club/intermediate players (~+250 to
    +350 Elo in rapid/blitz) and narrows sharply above 2200 Elo toward parity.
    A single flat offset (e.g. "+300 everywhere") pushes strong players into
    the wrong Elo band and distorts peer-normalized accuracy and pacing stats.

Leakage risks & failure modes:
    - Any optional user-supplied calibration or domain fine-tuning MUST split
      train/validation by ``player_username`` BEFORE fitting, and NEVER use
      fabricated BOT labels.
    - Primary failure modes are Elo-band boundary flips (1500, 2000, 2500)
      and out-of-distribution missing ``%eval`` games (clock-only mode).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.fetch_eval_games import assign_elo_band
from src.preprocessing import parse_time_control
from src.v25_features import (
    INVERSE_COMPLEXITY_Z_FEATURES,
    MAIA_ELO_BAND_TO_MODEL,
    MaiaDivergenceScorer,
    aggregate_v25_player_games,
    score_v25_player_games,
)
from src.v2_features import IPR_Z_FEATURES

# Explicit badge attached to all Chess.com lookups so OOD status is always visible.
OOD_BADGE_TEXT = "Experimental / Out-of-Distribution"
LIMITED_EVAL_BADGE_TEXT = "Experimental / Limited (Clock-Only)"

# Band boundary thresholds used by the frozen v2.5 model.
ELO_BAND_BOUNDARIES: tuple[float, float, float] = (1500.0, 2000.0, 2500.0)

# Piecewise (chesscom_elo, lichess_elo) knots by live time-control category.
# Strictly increasing in both coordinates so mapping is always monotonic.
# Offsets shrink smoothly from lower/mid pools toward high-rated parity.
_BLITZ_ANCHORS: tuple[tuple[float, float], ...] = (
    (400.0, 750.0),
    (800.0, 1130.0),
    (1000.0, 1310.0),
    (1200.0, 1480.0),
    (1500.0, 1730.0),
    (1800.0, 1980.0),
    (2000.0, 2140.0),
    (2200.0, 2290.0),
    (2400.0, 2445.0),
    (2600.0, 2615.0),
    (2800.0, 2800.0),
)
_RAPID_ANCHORS: tuple[tuple[float, float], ...] = (
    (400.0, 800.0),
    (800.0, 1180.0),
    (1000.0, 1360.0),
    (1200.0, 1540.0),
    (1500.0, 1790.0),
    (1800.0, 2030.0),
    (2000.0, 2180.0),
    (2200.0, 2320.0),
    (2400.0, 2465.0),
    (2600.0, 2625.0),
    (2800.0, 2800.0),
)
_BULLET_ANCHORS: tuple[tuple[float, float], ...] = (
    (400.0, 720.0),
    (800.0, 1080.0),
    (1000.0, 1260.0),
    (1200.0, 1430.0),
    (1500.0, 1685.0),
    (1800.0, 1935.0),
    (2000.0, 2100.0),
    (2200.0, 2260.0),
    (2400.0, 2425.0),
    (2600.0, 2605.0),
    (2800.0, 2800.0),
)
_CLASSICAL_ANCHORS: tuple[tuple[float, float], ...] = (
    (400.0, 780.0),
    (800.0, 1160.0),
    (1000.0, 1340.0),
    (1200.0, 1520.0),
    (1500.0, 1770.0),
    (1800.0, 2010.0),
    (2000.0, 2160.0),
    (2200.0, 2305.0),
    (2400.0, 2455.0),
    (2600.0, 2620.0),
    (2800.0, 2800.0),
)
_DEFAULT_ANCHORS: tuple[tuple[float, float], ...] = tuple(
    (bx, 0.5 * (by + ry)) for (bx, by), (_, ry) in zip(_BLITZ_ANCHORS, _RAPID_ANCHORS)
)

CHESSCOM_TO_LICHESS_ANCHORS: dict[str, tuple[tuple[float, float], ...]] = {
    "bullet": _BULLET_ANCHORS,
    "blitz": _BLITZ_ANCHORS,
    "rapid": _RAPID_ANCHORS,
    "classical": _CLASSICAL_ANCHORS,
    "default": _DEFAULT_ANCHORS,
}

# Empirical results from running evaluate_elo_offset_sensitivity() on the held-out
# v2.5 test split (data/processed/eval_subset_v25.parquet, 941 games / 1,880 player-games).
HELD_OUT_SENSITIVITY_META: dict[str, Any] = {
    "split": "test",
    "dataset": "eval_subset_v25.parquet",
    "n_games": 941,
    "n_player_games": 1880,
    "maia_recomputed": False,
}
HELD_OUT_SENSITIVITY_SUMMARY: list[dict[str, Any]] = [
    {
        "scenario": "flat_0",
        "offset_label": "raw (+0)",
        "n_player_games": 1880,
        "band_change_rate": 0.0,
        "maia_model_change_rate": 0.0,
        "cpl_z_mean_abs_shift": 0.0,
        "crit_cpl_mean_z_mean_shift": 0.0,
        "inv_complexity_z_mean_abs_shift": 0.0,
        "score_mean_abs_shift": 0.0,
        "human_fpr": 0.0053,
        "human_fpr_delta": 0.0,
        "human_fpr_2500_plus": 0.0208,
        "bot_recall": 0.8054,
    },
    {
        "scenario": "flat_100",
        "offset_label": "+100 Elo",
        "n_player_games": 1880,
        "band_change_rate": 0.1574,
        "maia_model_change_rate": 0.1441,
        "cpl_z_mean_abs_shift": 0.0421,
        "crit_cpl_mean_z_mean_shift": 0.0414,
        "inv_complexity_z_mean_abs_shift": 0.0629,
        "score_mean_abs_shift": 0.0026,
        "human_fpr": 0.0053,
        "human_fpr_delta": 0.0,
        "human_fpr_2500_plus": 0.0137,
        "bot_recall": 0.8054,
    },
    {
        "scenario": "flat_200",
        "offset_label": "+200 Elo",
        "n_player_games": 1880,
        "band_change_rate": 0.3452,
        "maia_model_change_rate": 0.3154,
        "cpl_z_mean_abs_shift": 0.0953,
        "crit_cpl_mean_z_mean_shift": 0.098,
        "inv_complexity_z_mean_abs_shift": 0.1261,
        "score_mean_abs_shift": 0.006,
        "human_fpr": 0.0047,
        "human_fpr_delta": -0.0006,
        "human_fpr_2500_plus": 0.0196,
        "bot_recall": 0.7946,
    },
    {
        "scenario": "flat_300",
        "offset_label": "+300 Elo",
        "n_player_games": 1880,
        "band_change_rate": 0.5277,
        "maia_model_change_rate": 0.4707,
        "cpl_z_mean_abs_shift": 0.15,
        "crit_cpl_mean_z_mean_shift": 0.1621,
        "inv_complexity_z_mean_abs_shift": 0.1851,
        "score_mean_abs_shift": 0.0093,
        "human_fpr": 0.0047,
        "human_fpr_delta": -0.0006,
        "human_fpr_2500_plus": 0.0138,
        "bot_recall": 0.7676,
    },
    {
        "scenario": "piecewise_mapped",
        "offset_label": "Piecewise Mapped (Chess.com→Lichess)",
        "n_player_games": 1880,
        "band_change_rate": 0.3213,
        "maia_model_change_rate": 0.3181,
        "cpl_z_mean_abs_shift": 0.092,
        "crit_cpl_mean_z_mean_shift": 0.0987,
        "inv_complexity_z_mean_abs_shift": 0.1145,
        "score_mean_abs_shift": 0.0054,
        "human_fpr": 0.0047,
        "human_fpr_delta": -0.0006,
        "human_fpr_2500_plus": 0.0185,
        "bot_recall": 0.7838,
    },
]


def normalize_time_control_category(time_control: str | None) -> str:
    """Normalize a time-control category name or raw PGN header into a curve key."""
    if time_control is None:
        return "default"
    raw = str(time_control).strip().lower()
    if not raw or raw in {"other", "unknown", "all", "daily", "correspondence", "-", "?"}:
        return "default"
    if raw in CHESSCOM_TO_LICHESS_ANCHORS:
        return raw
    _, _, cat = parse_time_control(raw)
    if cat in CHESSCOM_TO_LICHESS_ANCHORS:
        return cat
    return "default"


def _normalize_source(source: str | None) -> str:
    """Canonicalize rating source identifiers."""
    raw = str(source or "chesscom").strip().lower()
    if raw in {"chesscom", "chess.com", "chess_com"}:
        return "chesscom"
    if raw in {"lichess", "lichess.org"}:
        return "lichess"
    return "pgn"


def _interp_piecewise_monotonic(rating: float, anchors: Sequence[tuple[float, float]]) -> float:
    """Evaluate a strictly increasing piecewise-linear curve with slope-1 tails."""
    xs = [pt[0] for pt in anchors]
    ys = [pt[1] for pt in anchors]

    # Slope-1 extrapolation outside the knot range keeps offsets bounded while
    # preserving strict monotonicity for very low or grandmaster-level ratings.
    if rating <= xs[0]:
        return ys[0] + (rating - xs[0])
    if rating >= xs[-1]:
        return ys[-1] + (rating - xs[-1])
    return float(np.interp(rating, xs, ys))


def map_chesscom_to_lichess_elo(
    rating: float | int | None,
    time_control: str | None = None,
    source: str = "chesscom",
    custom_calibrator: Callable[[float, str], float] | None = None,
) -> dict[str, Any]:
    """Map a player rating into Lichess-equivalent Elo and band for the frozen v2.5 model.

    Returns a dictionary with:
    - ``mapped_elo``: estimated Lichess-equivalent rating (native rating for Lichess/PGN)
    - ``elo_band``: canonical v2.5 band (``<1500``, ``1500-2000``, ``2000-2500``, ``2500+``, ``unknown``)
    - ``offset_applied``: ``mapped_elo - raw_elo`` (``0.0`` for native Lichess/PGN)
    - ``confidence_tier``: ``native_in_distribution`` | ``user_calibrated`` | ``moderate`` | ``low`` | ``unavailable``
    - ``ood_badge``: explicit ``"Experimental / Out-of-Distribution"`` badge for Chess.com
    - ``is_out_of_distribution``: boolean flag for UI/CLI transparency
    - ``raw_elo``, ``raw_elo_band``, ``time_control_category``, ``near_band_boundary``, ``source``, ``calibration_mode``
    """
    src = _normalize_source(source)
    tc_cat = normalize_time_control_category(time_control)
    is_ood = src == "chesscom"
    ood_badge = OOD_BADGE_TEXT if is_ood else None

    # Handle missing / non-finite ratings cleanly without fabricating a default Elo.
    try:
        raw_elo = float(rating) if rating is not None else float("nan")
    except (TypeError, ValueError):
        raw_elo = float("nan")

    if not np.isfinite(raw_elo):
        return {
            "mapped_elo": float("nan"),
            "elo_band": "unknown",
            "offset_applied": float("nan"),
            "confidence_tier": "unavailable",
            "ood_badge": ood_badge,
            "is_out_of_distribution": is_ood,
            "raw_elo": float("nan"),
            "raw_elo_band": "unknown",
            "time_control_category": tc_cat,
            "near_band_boundary": False,
            "source": src,
            "calibration_mode": "unavailable",
        }

    raw_band = assign_elo_band(raw_elo)

    if not is_ood:
        return {
            "mapped_elo": raw_elo,
            "elo_band": raw_band,
            "offset_applied": 0.0,
            "confidence_tier": "native_in_distribution",
            "ood_badge": None,
            "is_out_of_distribution": False,
            "raw_elo": raw_elo,
            "raw_elo_band": raw_band,
            "time_control_category": tc_cat,
            "near_band_boundary": False,
            "source": src,
            "calibration_mode": "native",
        }

    if custom_calibrator is not None:
        mapped_elo = float(custom_calibrator(raw_elo, tc_cat))
        calibration_mode = "user_calibrated"
    else:
        anchors = CHESSCOM_TO_LICHESS_ANCHORS[tc_cat]
        mapped_elo = _interp_piecewise_monotonic(raw_elo, anchors)
        calibration_mode = "piecewise_heuristic"

    offset_applied = mapped_elo - raw_elo
    mapped_band = assign_elo_band(mapped_elo)
    near_boundary = any(abs(mapped_elo - cut) <= 50.0 for cut in ELO_BAND_BOUNDARIES)

    if custom_calibrator is not None:
        confidence_tier = "user_calibrated"
    elif tc_cat == "default" or raw_elo < 800.0 or raw_elo > 2500.0 or near_boundary:
        # Unknown time control, extreme pool tails, or band-borderline ratings carry higher error.
        confidence_tier = "low"
    else:
        confidence_tier = "moderate"

    return {
        "mapped_elo": float(mapped_elo),
        "elo_band": mapped_band,
        "offset_applied": float(offset_applied),
        "confidence_tier": confidence_tier,
        "ood_badge": ood_badge,
        "is_out_of_distribution": True,
        "raw_elo": raw_elo,
        "raw_elo_band": raw_band,
        "time_control_category": tc_cat,
        "near_band_boundary": near_boundary,
        "source": src,
        "calibration_mode": calibration_mode,
    }


def _is_finite_number(val: Any) -> bool:
    """Return True when ``val`` can be parsed as a finite float."""
    try:
        return val is not None and bool(np.isfinite(float(val)))
    except (TypeError, ValueError):
        return False


def format_rating_pill(
    elo_mapping: dict[str, Any],
    fallback_band_label: str = "similarly rated",
) -> str:
    """Format a single consistent rating pill from ``elo_mapping``.

    Reads ``raw_mean_elo`` and ``mapped_mean_elo`` from the exact same mapping
    dictionary so Chess.com lookups never accidentally print ``1405 -> 1405``
    when the mapped Lichess rating differs (e.g., ``1711``).
    """
    raw_elo = elo_mapping.get("raw_mean_elo")
    mapped_elo = elo_mapping.get("mapped_mean_elo")
    is_ood = bool(elo_mapping.get("is_out_of_distribution", False))

    if is_ood and _is_finite_number(raw_elo) and _is_finite_number(mapped_elo):
        return f"~{round(float(raw_elo))} Chess.com → ~{round(float(mapped_elo))} est. Lichess"

    # For native Lichess / generic PGN games, raw and mapped ratings are identical.
    if _is_finite_number(raw_elo):
        return f"~{round(float(raw_elo))} Elo ({fallback_band_label})"
    if _is_finite_number(mapped_elo):
        return f"~{round(float(mapped_elo))} Elo ({fallback_band_label})"
    return str(fallback_band_label)


def build_peer_context(
    elo_mapping: dict[str, Any],
    band_label: str,
) -> dict[str, str]:
    """Build platform-aware peer comparison wording anchored to the player's real rating.

    Why this matters:
    A ~1405 Chess.com Rapid player maps to ~1711 Lichess under our Elo curve, which
    puts them inside the frozen v2.5 ``1500-2000`` Lichess band. Calling them "a
    1500–2000 player" on Tab 1 confuses users — instead we anchor wording to their
    actual Chess.com Elo while transparently noting the Lichess peer benchmark.
    """
    rating_pill = format_rating_pill(elo_mapping, fallback_band_label=band_label)
    raw_elo = elo_mapping.get("raw_mean_elo")
    mapped_elo = elo_mapping.get("mapped_mean_elo")
    is_ood = bool(elo_mapping.get("is_out_of_distribution", False))

    if is_ood and _is_finite_number(raw_elo) and _is_finite_number(mapped_elo):
        raw_r = round(float(raw_elo))
        map_r = round(float(mapped_elo))
        # Round the Lichess peer benchmark to the nearest 10 Elo for crisp readability.
        map_r10 = int(round(map_r / 10.0) * 10)
        return {
            "rating_pill": rating_pill,
            "player_desc": f"a ~{raw_r} Chess.com player",
            "player_with_benchmark": (
                f"a ~{raw_r} Chess.com player (benchmarked against ~{map_r10} Lichess peers)"
            ),
            "peers_short": f"~{raw_r} Chess.com players (~{map_r10} Lichess eq.)",
            "typical_human": f"Typical ~{raw_r} Chess.com peer (~{map_r10} Lichess eq.)",
        }

    return {
        "rating_pill": rating_pill,
        "player_desc": f"a {band_label} player",
        "player_with_benchmark": f"a {band_label} player",
        "peers_short": f"{band_label} players",
        "typical_human": f"Typical {band_label} human",
    }


# ---------------------------------------------------------------------------
# Optional User-Supplied Calibration / Fine-Tuning Hooks (Zero Fabricated Labels)
# ---------------------------------------------------------------------------


def fit_user_elo_mapping(
    paired_df: pd.DataFrame,
    chesscom_col: str = "chesscom_elo",
    lichess_col: str = "lichess_elo",
    tc_col: str = "time_control_cat",
    group_col: str = "player_username",
    min_samples: int = 10,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[Callable[[float, str], float], dict[str, Any]]:
    """Fit a monotonic Elo-mapping calibrator on *user-supplied* paired ratings.

    Leakage rule: splits train/validation (grouped by ``player_username`` when present)
    BEFORE fitting ``IsotonicRegression`` or the mean-offset dummy baseline.
    """
    if chesscom_col not in paired_df.columns or lichess_col not in paired_df.columns:
        raise ValueError(
            f"paired_df must contain user-supplied columns {chesscom_col!r} and {lichess_col!r}."
        )

    work = paired_df.copy()
    work[chesscom_col] = pd.to_numeric(work[chesscom_col], errors="coerce")
    work[lichess_col] = pd.to_numeric(work[lichess_col], errors="coerce")
    work = work.dropna(subset=[chesscom_col, lichess_col]).reset_index(drop=True)
    if len(work) < min_samples:
        raise ValueError(
            f"Need at least {min_samples} finite paired rating rows to fit a custom mapping; "
            f"got {len(work)}."
        )

    if tc_col in work.columns:
        work["_tc"] = work[tc_col].map(normalize_time_control_category)
    else:
        work["_tc"] = "default"

    # Group-aware split prevents the same dual-account player from leaking across train/val.
    if group_col in work.columns and work[group_col].nunique() >= 5:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        tr_idx, va_idx = next(gss.split(work, groups=work[group_col]))
    else:
        idx = np.arange(len(work))
        tr_idx, va_idx = train_test_split(idx, test_size=test_size, random_state=random_state)

    tr_df = work.iloc[tr_idx]
    va_df = work.iloc[va_idx]

    # Global monotonic isotonic curve (guaranteed non-decreasing).
    global_iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
    global_iso.fit(tr_df[chesscom_col].to_numpy(dtype=float), tr_df[lichess_col].to_numpy(dtype=float))

    # Optional per-time-control isotonic curves when enough training rows exist.
    tc_models: dict[str, IsotonicRegression] = {}
    for tc_name, grp in tr_df.groupby("_tc"):
        if tc_name != "default" and len(grp) >= min_samples:
            iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
            iso.fit(grp[chesscom_col].to_numpy(dtype=float), grp[lichess_col].to_numpy(dtype=float))
            tc_models[str(tc_name)] = iso

    def calibrator(rating: float, tc_cat: str) -> float:
        norm_tc = normalize_time_control_category(tc_cat)
        model = tc_models.get(norm_tc, global_iso)
        return float(model.predict([float(rating)])[0])

    # Validation metrics vs. a flat mean-offset dummy baseline.
    mean_offset = float((tr_df[lichess_col] - tr_df[chesscom_col]).mean())
    y_val = va_df[lichess_col].to_numpy(dtype=float)
    dummy_pred = va_df[chesscom_col].to_numpy(dtype=float) + mean_offset
    iso_pred = np.array(
        [calibrator(r, t) for r, t in zip(va_df[chesscom_col], va_df["_tc"])],
        dtype=float,
    )

    metrics = {
        "n_train": int(len(tr_df)),
        "n_val": int(len(va_df)),
        "tc_specific_models": sorted(tc_models.keys()),
        "isotonic_mae": float(mean_absolute_error(y_val, iso_pred)),
        "isotonic_rmse": float(root_mean_squared_error(y_val, iso_pred)),
        "isotonic_r2": float(r2_score(y_val, iso_pred)) if len(y_val) >= 2 and np.std(y_val) > 0 else float("nan"),
        "dummy_mean_offset": mean_offset,
        "dummy_mae": float(mean_absolute_error(y_val, dummy_pred)),
        "dummy_rmse": float(root_mean_squared_error(y_val, dummy_pred)),
        "dummy_r2": float(r2_score(y_val, dummy_pred)) if len(y_val) >= 2 and np.std(y_val) > 0 else float("nan"),
    }
    return calibrator, metrics


def _safe_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def fit_user_domain_calibrator(
    labeled_pg_df: pd.DataFrame,
    bundle: dict[str, Any],
    target_col: str = "is_bot",
    group_col: str = "player_username",
    min_per_class: int = 10,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    """Optional Platt-like recalibration hook using *user-supplied* verified labels.

    Strictly refuses fabricated or single-class labels. Leaves the frozen v2.5
    ``bundle`` untouched and fits a lightweight log-odds recalibrator inside a
    group-aware train/validation split using ``sklearn.pipeline.Pipeline``.
    """
    if target_col not in labeled_pg_df.columns:
        raise ValueError(
            f"Missing user-supplied label column {target_col!r}. This hook never fabricates bot labels."
        )

    y_all = pd.to_numeric(labeled_pg_df[target_col], errors="coerce")
    valid_mask = y_all.isin([0, 1])
    work = labeled_pg_df.loc[valid_mask].copy().reset_index(drop=True)
    y = y_all.loc[valid_mask].to_numpy(dtype=int)

    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos < min_per_class or n_neg < min_per_class:
        raise ValueError(
            f"Need at least {min_per_class} verified examples per class to recalibrate "
            f"(found human={n_neg}, bot={n_pos}). No labels are fabricated."
        )

    # Split by account username when available so repeated games stay isolated.
    if group_col in work.columns and work[group_col].nunique() >= 4:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        tr_idx, va_idx = next(gss.split(work, y, groups=work[group_col]))
    else:
        tr_idx, va_idx = train_test_split(
            np.arange(len(work)), test_size=test_size, stratify=y, random_state=random_state
        )

    tr_df, va_df = work.iloc[tr_idx], work.iloc[va_idx]
    y_tr, y_va = y[tr_idx], y[va_idx]
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_va)) < 2:
        raise ValueError("Train/validation group split collapsed a class; supply more unique accounts.")

    # Compute frozen base scores first (zero mutation to bundle).
    tr_base = score_v25_player_games(bundle, tr_df)["bot_score"].to_numpy(dtype=float)
    va_base = score_v25_player_games(bundle, va_df)["bot_score"].to_numpy(dtype=float)
    X_tr = _safe_logit(tr_base).reshape(-1, 1)
    X_va = _safe_logit(va_base).reshape(-1, 1)

    cal_pipe = Pipeline([("scaler", StandardScaler()), ("platt", LogisticRegression())])
    cal_pipe.fit(X_tr, y_tr)
    va_cal = cal_pipe.predict_proba(X_va)[:, 1]
    va_pred = (va_cal >= 0.5).astype(int)

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_tr, y_tr)
    dummy_pred = dummy.predict(X_va)

    def predict_proba(pg_df: pd.DataFrame) -> np.ndarray:
        base_p = score_v25_player_games(bundle, pg_df)["bot_score"].to_numpy(dtype=float)
        return cal_pipe.predict_proba(_safe_logit(base_p).reshape(-1, 1))[:, 1]

    return {
        "pipeline": cal_pipe,
        "predict_proba": predict_proba,
        "n_train": int(len(tr_df)),
        "n_val": int(len(va_df)),
        "val_metrics": {
            "pr_auc": float(average_precision_score(y_va, va_cal)),
            "brier": float(brier_score_loss(y_va, va_cal)),
            "macro_f1": float(f1_score(y_va, va_pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_va, va_pred, average="weighted", zero_division=0)),
            "classification_report": classification_report(
                y_va, va_pred, output_dict=True, zero_division=0
            ),
        },
        "dummy_metrics": {
            "macro_f1": float(f1_score(y_va, dummy_pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_va, dummy_pred, average="weighted", zero_division=0)),
        },
    }


# ---------------------------------------------------------------------------
# Offset Sensitivity & Band-Invariance Evaluation Helper
# ---------------------------------------------------------------------------


def evaluate_elo_offset_sensitivity(
    moves_df: pd.DataFrame,
    bundle: dict[str, Any],
    offsets: Sequence[int | float] = (0, 100, 200, 300),
    maia_scorer: MaiaDivergenceScorer | None = None,
    recompute_maia: bool = False,
) -> pd.DataFrame:
    """Measure how key v2.5 features, Maia band choices, and human FPR shift across Elo offsets.

    Compares flat additive offsets (default: ``0, +100, +200, +300``) and the
    piecewise time-control-aware Chess.com mapper (``"piecewise_mapped"``)
    against raw ratings (``offset=0``) without mutating the frozen bundle.
    """
    if moves_df.empty:
        return pd.DataFrame()

    # Aggregate base features once; time_control_cat is carried ONLY for mapping scenarios
    # and is never passed into the model's feature transformers.
    scorer = maia_scorer if maia_scorer is not None else MaiaDivergenceScorer(cache_path=None)
    base_pg, post_moves, _ = aggregate_v25_player_games(
        moves_df,
        min_ply=11,
        maia_scorer=scorer,
    )
    if base_pg.empty:
        return pd.DataFrame()

    if "time_control_cat" in moves_df.columns:
        tc_map = (
            moves_df.assign(color=np.where(moves_df["is_white"] == 1, "white", "black"))
            .groupby(["game_id", "color"], as_index=False)["time_control_cat"]
            .first()
        )
        tc_lookup = base_pg[["game_id", "color"]].merge(tc_map, on=["game_id", "color"], how="left")[
            "time_control_cat"
        ].tolist()
    else:
        tc_lookup = ["default"] * len(base_pg)

    ipr_norm = bundle["ipr_normalizer"]
    inv_norm = bundle["inv_complexity_normalizer"]
    thr = float(bundle["single_game_threshold"])
    has_labels = "is_bot" in base_pg.columns and base_pg["is_bot"].isin([0, 1]).all()
    y_true = base_pg["is_bot"].to_numpy(dtype=int) if has_labels else None

    def _run_scenario(label: str, mapped_elos: np.ndarray, bands: list[str]) -> dict[str, Any]:
        work_pg = base_pg.copy()
        work_pg["player_elo"] = mapped_elos
        work_pg["elo_band"] = bands

        if recompute_maia and maia_scorer is not None:
            # Optional full Maia re-score under shifted elo_band (slow on large splits).
            work_post = post_moves.copy()
            band_map = dict(zip(zip(work_pg["game_id"], work_pg["color"]), bands))
            work_post["elo_band"] = [
                band_map.get((g, c), "unknown")
                for g, c in zip(work_post["game_id"], work_post["color"])
            ]
            maia_df, _ = maia_scorer.score_player_games(moves_df, work_post)
            for col in ("maia_mean_prob", "maia_inhuman_count", "maia_inhuman_rate", "n_maia_scored"):
                if col in work_pg.columns:
                    work_pg = work_pg.drop(columns=[col])
            if not maia_df.empty:
                work_pg = work_pg.merge(maia_df, on=["game_id", "color"], how="left")
            else:
                work_pg["maia_mean_prob"] = np.nan
                work_pg["maia_inhuman_count"] = np.nan
                work_pg["maia_inhuman_rate"] = np.nan
                work_pg["n_maia_scored"] = 0

        ipr_z = ipr_norm.transform(work_pg)
        inv_z = inv_norm.transform(work_pg)
        scores = score_v25_player_games(bundle, work_pg)["bot_score"].to_numpy(dtype=float)
        maia_models = [MAIA_ELO_BAND_TO_MODEL.get(b, MAIA_ELO_BAND_TO_MODEL["unknown"]) for b in bands]

        return {
            "label": label,
            "bands": bands,
            "maia_models": maia_models,
            "ipr_z": ipr_z[list(IPR_Z_FEATURES)].to_numpy(dtype=float),
            "crit_cpl_mean_z": ipr_z["crit_cpl_mean_z"].to_numpy(dtype=float),
            "inv_z": inv_z[list(INVERSE_COMPLEXITY_Z_FEATURES)].to_numpy(dtype=float),
            "scores": scores,
            "preds": (scores >= thr).astype(int),
        }

    raw_elos = base_pg["player_elo"].to_numpy(dtype=float)

    # Always compute the raw (offset=0) reference first.
    ref_bands = [assign_elo_band(e) for e in raw_elos]
    ref = _run_scenario("raw (+0)", raw_elos, ref_bands)

    scenarios: list[tuple[str, str, np.ndarray, list[str]]] = []
    for off in offsets:
        off_f = float(off)
        lbl = "raw (+0)" if off_f == 0 else f"{off_f:+.0f} Elo"
        shifted = np.where(np.isfinite(raw_elos), raw_elos + off_f, np.nan)
        bands = [assign_elo_band(e) for e in shifted]
        scenarios.append((f"flat_{int(off_f)}", lbl, shifted, bands))

    # Add piecewise time-control-aware Chess.com mapper scenario.
    pw_results = [
        map_chesscom_to_lichess_elo(e, time_control=tc, source="chesscom")
        for e, tc in zip(raw_elos, tc_lookup)
    ]
    pw_elos = np.array([r["mapped_elo"] for r in pw_results], dtype=float)
    pw_bands = [str(r["elo_band"]) for r in pw_results]
    scenarios.append(("piecewise_mapped", "Piecewise Mapped (Chess.com→Lichess)", pw_elos, pw_bands))

    def _safe_mean_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
        mask = np.isfinite(a) & np.isfinite(b)
        return float(np.mean(np.abs(a[mask] - b[mask]))) if mask.any() else float("nan")

    def _safe_mean_signed_diff(a: np.ndarray, b: np.ndarray) -> float:
        mask = np.isfinite(a) & np.isfinite(b)
        return float(np.mean(a[mask] - b[mask])) if mask.any() else float("nan")

    ref_human_fpr = float("nan")
    if y_true is not None and (y_true == 0).any():
        h_mask = y_true == 0
        ref_human_fpr = float(ref["preds"][h_mask].mean())

    rows: list[dict[str, Any]] = []
    for scen_id, label, m_elos, bands in scenarios:
        res = ref if label == "raw (+0)" else _run_scenario(label, m_elos, bands)
        band_chg = float(np.mean([a != b for a, b in zip(res["bands"], ref["bands"])]))
        maia_chg = float(np.mean([a != b for a, b in zip(res["maia_models"], ref["maia_models"])]))

        human_fpr = float("nan")
        human_fpr_delta = float("nan")
        human_fpr_2500 = float("nan")
        bot_recall = float("nan")
        if y_true is not None:
            h_mask = y_true == 0
            b_mask = y_true == 1
            if h_mask.any():
                human_fpr = float(res["preds"][h_mask].mean())
                human_fpr_delta = human_fpr - ref_human_fpr
            h2500_mask = h_mask & (np.array(res["bands"]) == "2500+")
            if h2500_mask.any():
                human_fpr_2500 = float(res["preds"][h2500_mask].mean())
            if b_mask.any():
                bot_recall = float(res["preds"][b_mask].mean())

        rows.append(
            {
                "scenario": scen_id,
                "offset_label": label,
                "n_player_games": int(len(base_pg)),
                "band_change_rate": round(band_chg, 4),
                "maia_model_change_rate": round(maia_chg, 4),
                "cpl_z_mean_abs_shift": round(_safe_mean_abs_diff(res["ipr_z"], ref["ipr_z"]), 4),
                "crit_cpl_mean_z_mean_shift": round(
                    _safe_mean_signed_diff(res["crit_cpl_mean_z"], ref["crit_cpl_mean_z"]), 4
                ),
                "inv_complexity_z_mean_abs_shift": round(
                    _safe_mean_abs_diff(res["inv_z"], ref["inv_z"]), 4
                ),
                "score_mean_abs_shift": round(_safe_mean_abs_diff(res["scores"], ref["scores"]), 4),
                "human_fpr": round(human_fpr, 4) if np.isfinite(human_fpr) else float("nan"),
                "human_fpr_delta": round(human_fpr_delta, 4) if np.isfinite(human_fpr_delta) else float("nan"),
                "human_fpr_2500_plus": round(human_fpr_2500, 4) if np.isfinite(human_fpr_2500) else float("nan"),
                "bot_recall": round(bot_recall, 4) if np.isfinite(bot_recall) else float("nan"),
            }
        )

    return pd.DataFrame(rows)
