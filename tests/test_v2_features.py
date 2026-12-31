"""Unit tests for src/v2_features.py."""

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.v2_features import (  # noqa: E402
    EloBandIPRNormalizer,
    FORMAT_METADATA_COLS,
    RAW_CPL_FEATURES,
    aggregate_v2_player_games,
    annotate_move_eval_signals,
    build_v2_preprocessor,
    compute_complexity_time_corr,
    compute_lag1_autocorr,
    compute_think_time_entropy,
    fit_human_timing_reference,
    format_game_report,
    rollup_scores_by_username,
)


def _make_synthetic_game(
    game_id: str,
    n_plies: int = 16,
    white_elo: float = 2100.0,
    black_elo: float = 2100.0,
    white_is_bot: int = 0,
    black_is_bot: int = 0,
    evals: list[float] | None = None,
    think_times: list[float] | None = None,
    time_ratios: list[float] | None = None,
    include_format_cols: bool = True,
) -> pd.DataFrame:
    """Build a minimal move-level DataFrame mimicking eval_subset.parquet."""
    rows = []
    for ply in range(1, n_plies + 1):
        is_white = int(ply % 2 == 1)
        ev = evals[ply - 1] if evals is not None else 0.1 * ((-1) ** ply)
        tt = think_times[ply - 1] if think_times is not None else float((ply % 5) + 1)
        tr = time_ratios[ply - 1] if time_ratios is not None else max(0.05, 1.0 - ply / (n_plies + 2))
        row = {
            "game_id": game_id,
            "ply": ply,
            "is_white": is_white,
            "player_elo": white_elo if is_white else black_elo,
            "opponent_elo": black_elo if is_white else white_elo,
            "elo_diff": (white_elo - black_elo) if is_white else (black_elo - white_elo),
            "elo_band": "2000-2500",
            "player_username": f"{game_id}_{'W' if is_white else 'B'}",
            "clk_sec": 300.0 * tr,
            "think_time_sec": tt,
            "time_ratio": tr,
            "is_low_time": int(tr < 0.1),
            "is_bot": white_is_bot if is_white else black_is_bot,
            "eval_cp": ev,
            "split": "train",
            "source": "local_pgn_zst",
        }
        if include_format_cols:
            row["base_sec"] = 300.0
            row["inc_sec"] = 3.0
            row["time_control_cat"] = "blitz"
        rows.append(row)
    return pd.DataFrame(rows)


def test_annotate_move_eval_signals_cpl_capping_and_no_imputation():
    # White plays ply 1 (+0.50), Black ply 2 (+0.50), White blunders ply 3 to -8.00 (850 cp loss, still critical),
    # Black misses nothing on ply 4 (-100.00 mate for Black -> Black gains, CPL clamped to 0),
    # White ply 5 has missing eval (NaN must propagate, never imputed),
    # Black ply 6 has +100.00 after NaN -> CPL must remain NaN.
    df = _make_synthetic_game(
        "G1",
        n_plies=6,
        evals=[0.50, 0.50, -8.00, -100.0, np.nan, 100.0],
    )
    out = annotate_move_eval_signals(df, cpl_cap_cp=1000.0, critical_eval_pawns=3.0)

    # Ply 3 (White): prev_eval=+0.50 -> eval=-8.00 => White loses 850 cp; prev_eval is critical (|0.50| <= 3.0).
    p3 = out.loc[out["ply"] == 3].iloc[0]
    assert p3["cpl_cp"] == pytest.approx(850.0)
    assert p3["eval_swing_cp"] == pytest.approx(-850.0)
    assert bool(p3["is_critical"]) is True
    assert p3["is_blunder_200"] == pytest.approx(1.0)
    assert p3["prev_eval_delta_cp"] == pytest.approx(0.0)

    # Ply 4 (Black): prev_eval=-8.00 (non-critical) -> eval=-100.00 => Black gains, CPL clamped to 0.
    p4 = out.loc[out["ply"] == 4].iloc[0]
    assert p4["cpl_cp"] == pytest.approx(0.0)
    assert bool(p4["is_critical"]) is False
    # Opponent's previous move (ply 3) swung eval from +0.50 to -8.00 (850 cp tension).
    assert p4["prev_eval_delta_cp"] == pytest.approx(850.0)

    # Ply 5 & 6 touch NaN eval -> CPL stays NaN (never imputed).
    assert np.isnan(out.loc[out["ply"] == 5, "cpl_cp"].iloc[0])
    assert np.isnan(out.loc[out["ply"] == 6, "cpl_cp"].iloc[0])

    # Mate swing cap: check 100 -> -100 clamps to 1000 cp.
    mate_df = _make_synthetic_game("G2", n_plies=6, evals=[0.0, 100.0, -100.0, -100.0, 0.0, 0.0])
    mate_out = annotate_move_eval_signals(mate_df, cpl_cap_cp=1000.0)
    assert mate_out.loc[mate_out["ply"] == 3, "cpl_cp"].iloc[0] == pytest.approx(1000.0)


def test_timing_cadence_metrics():
    # Entropy: constant series -> 0.0 bits; spread across bins -> strictly higher; empty -> NaN.
    assert compute_think_time_entropy([2.0, 2.0, 2.0, 2.0]) == pytest.approx(0.0)
    assert compute_think_time_entropy([0.0, 2.0, 6.0, 15.0, 40.0]) > 2.0
    assert np.isnan(compute_think_time_entropy([]))

    # Lag-1 autocorrelation: monotonic sequence -> strongly positive; constant or short -> NaN.
    assert compute_lag1_autocorr([1.0, 2.0, 3.0, 4.0, 5.0]) > 0.9
    assert np.isnan(compute_lag1_autocorr([2.0, 2.0, 2.0, 2.0]))
    assert np.isnan(compute_lag1_autocorr([1.0, 2.0]))

    # Complexity-time correlation: must not emit ConstantInputWarning on constant inputs.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert np.isnan(compute_complexity_time_corr([50.0, 50.0, 50.0, 50.0], [1.0, 2.0, 3.0, 4.0]))
        assert np.isnan(compute_complexity_time_corr([10.0, 20.0, 30.0], [2.0, 2.0, 2.0]))
        assert np.isnan(compute_complexity_time_corr([10.0, 20.0], [1.0, 2.0]))
    assert len(caught) == 0

    rho = compute_complexity_time_corr([5.0, 20.0, 80.0, 200.0, 500.0], [1.0, 2.0, 5.0, 10.0, 25.0])
    assert rho == pytest.approx(1.0)


def test_aggregate_v2_player_games_filters_opening_and_excludes_format():
    # Create a 14-ply game where evals are +5.0 after ply 10 (decided position -> 0 critical moves post-opening).
    evals = [0.0] * 10 + [5.0, 5.1, 5.2, 5.3]
    df = _make_synthetic_game("DECIDED", n_plies=14, evals=evals, include_format_cols=True)
    # Give ply 10 a distinct eval so we can verify ply 11 uses ply 10 (not NaN) as prev_eval.
    df.loc[df["ply"] == 10, "eval_cp"] = 4.5

    pg_df, post_moves = aggregate_v2_player_games(df, min_ply=11)

    # Opening plies (<= 10) dropped from post_moves; two player-game rows produced.
    assert (post_moves["ply"] >= 11).all()
    assert len(pg_df) == 2
    assert set(pg_df["color"]) == {"white", "black"}

    # Ply 11 (White) must reference ply 10's eval (+4.5) as prev_eval -> swing = +50 cp, CPL = 0.
    ply11 = post_moves.loc[post_moves["ply"] == 11].iloc[0]
    assert ply11["prev_eval"] == pytest.approx(4.5)
    assert ply11["eval_swing_cp"] == pytest.approx(50.0)

    # Format metadata strictly excluded.
    for col in FORMAT_METADATA_COLS:
        assert col not in pg_df.columns

    # Zero critical moves post-opening -> critical CPL columns remain NaN (never imputed).
    assert (pg_df["n_crit_moves"] == 0).all()
    assert pg_df["crit_cpl_mean"].isna().all()
    assert pg_df["crit_cpl_median"].isna().all()


def test_elo_band_ipr_normalizer_train_human_only_and_no_imputation():
    rows = []
    # 3 human rows in 2000-2500 with cpl_mean = 50, 60, 70 -> mean=60, std=10 (ddof=1).
    for i, val in enumerate([50.0, 60.0, 70.0]):
        r = {c: val for c in RAW_CPL_FEATURES}
        r["elo_band"] = "2000-2500"
        r["is_bot"] = 0
        rows.append(r)
    # 1 extreme BOT row in the same band -> must NOT skew human-only baseline.
    bot_r = {c: 0.0 for c in RAW_CPL_FEATURES}
    bot_r["elo_band"] = "2000-2500"
    bot_r["is_bot"] = 1
    rows.append(bot_r)
    train_df = pd.DataFrame(rows)
    y_train = train_df["is_bot"].to_numpy()

    norm = EloBandIPRNormalizer(cols=RAW_CPL_FEATURES, elo_band_col="elo_band", human_only=True)
    norm.fit(train_df, y_train)
    assert norm.band_stats_["2000-2500"]["cpl_mean"]["mean"] == pytest.approx(60.0)
    assert norm.band_stats_["2000-2500"]["cpl_mean"]["std"] == pytest.approx(10.0)

    # Test transform preserves NaN and falls back to global stats for unseen Elo band.
    test_df = pd.DataFrame(
        [
            {**{c: 40.0 for c in RAW_CPL_FEATURES}, "elo_band": "2000-2500"},
            {**{c: np.nan for c in RAW_CPL_FEATURES}, "elo_band": "2000-2500"},
            {**{c: 80.0 for c in RAW_CPL_FEATURES}, "elo_band": "unseen-band"},
        ]
    )
    zt = norm.transform(test_df)
    assert list(zt.columns) == list(norm.get_feature_names_out())
    assert zt.loc[0, "cpl_mean_z"] == pytest.approx(-2.0)
    assert np.isnan(zt.loc[1, "cpl_mean_z"])
    assert zt.loc[2, "cpl_mean_z"] == pytest.approx(2.0)

    # Works cleanly inside sklearn ColumnTransformer / Pipeline.
    ct = build_v2_preprocessor("ipr")
    assert isinstance(ct, ColumnTransformer)
    out = ct.fit_transform(train_df, y_train)
    assert isinstance(out, pd.DataFrame)
    assert len(out.columns) == len(RAW_CPL_FEATURES)
    assert all(col.endswith("_z") for col in out.columns)
    pipe = Pipeline([("preprocess", ct)])
    assert pipe.transform(test_df).shape == (3, len(RAW_CPL_FEATURES))


def test_format_game_report_and_username_rollup():
    g1 = _make_synthetic_game("R1", n_plies=20, evals=[0.2 * ((-1) ** p) for p in range(20)])
    g2 = _make_synthetic_game("R2", n_plies=20, evals=[0.1 * ((-1) ** p) for p in range(20)], white_is_bot=1)
    g2["player_username"] = np.where(g2["is_white"] == 1, "bot_alpha", "hum_beta")
    g3 = _make_synthetic_game("R3", n_plies=20, evals=[0.3 * ((-1) ** p) for p in range(20)], white_is_bot=1)
    g3["player_username"] = np.where(g3["is_white"] == 1, "bot_alpha", "hum_gamma")

    moves_all = pd.concat([g1, g2, g3], ignore_index=True)
    pg_df, post_moves = aggregate_v2_player_games(moves_all, min_ply=11)

    norm = EloBandIPRNormalizer(human_only=True).fit(pg_df, pg_df["is_bot"].to_numpy())
    tref = fit_human_timing_reference(pg_df)

    sample_row = pg_df[(pg_df["game_id"] == "R2") & (pg_df["color"] == "white")].iloc[0]
    report = format_game_report(
        pg_row=sample_row,
        moves_df=post_moves,
        score=0.9234,
        threshold=0.8000,
        ipr_normalizer=norm,
        timing_ref=tref,
        top_k_moves=3,
    )
    assert "FLAGGED FOR REVIEW" in report
    assert "0.9234" in report
    assert "Signal 1 — Behavioral Timing Cadence" in report
    assert "Signal 2 — IPR-Inspired Move Quality" in report
    assert "IPR Surprise (crit CPL mean):" in report
    assert "#1 ply" in report and "#2 ply" in report and "#3 ply" in report

    # Verify username rollup aggregates multi-game scores cleanly.
    scored = pg_df.copy()
    scored["bot_score"] = np.where(scored["is_bot"] == 1, 0.9, 0.1)
    rollup = rollup_scores_by_username(scored, score_col="bot_score", threshold=0.8)
    bot_row = rollup[rollup["player_username"] == "bot_alpha"].iloc[0]
    assert bot_row["n_games"] == 2
    assert bot_row["n_flagged"] == 2
    assert bot_row["flagged_rate"] == pytest.approx(1.0)
    assert bot_row["mean_score"] == pytest.approx(0.9)
