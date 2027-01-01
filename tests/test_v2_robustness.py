"""Unit tests for src/v2_robustness.py and exported models/v2_ipr_detector.joblib."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.v2_features import (  # noqa: E402
    COMBINED_FEATURES,
    ELO_BAND_ORDER,
    FORMAT_METADATA_COLS,
    aggregate_v2_player_games,
    format_game_report,
)
from src.v2_robustness import (  # noqa: E402
    build_split_verification_table,
    fit_uncalibrated_and_calibrated_v2,
    load_v2_detector_artifact,
    run_source_confound_audit,
    save_v2_detector_artifact,
    score_player_games,
    split_zero_bot_overlap,
    tune_xgb_group_cv,
)


def _make_move_rows(
    game_id: str,
    white_user: str,
    black_user: str,
    white_is_bot: int,
    black_is_bot: int,
    elo_band: str = "2000-2500",
    source: str = "local_pgn_zst",
    n_plies: int = 16,
    seed: int = 0,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    elo_map = {"<1500": 1350.0, "1500-2000": 1750.0, "2000-2500": 2250.0, "2500+": 2650.0}
    elo = elo_map[elo_band]
    rows = []
    ev = 0.2
    for ply in range(1, n_plies + 1):
        is_white = int(ply % 2 == 1)
        is_bot = white_is_bot if is_white else black_is_bot
        step = float(rng.normal(0.0, 0.05 if is_bot else 0.45))
        ev = float(np.clip(ev + step, -8.0, 8.0))
        tt = float(max(0.0, rng.normal(2.0 if is_bot else 4.0, 0.5 if is_bot else 2.5)))
        tr = max(0.05, 1.0 - ply / (n_plies + 2))
        rows.append(
            {
                "game_id": game_id,
                "ply": ply,
                "is_white": is_white,
                "player_elo": elo,
                "opponent_elo": elo,
                "elo_diff": 0.0,
                "elo_band": elo_band,
                "player_username": white_user if is_white else black_user,
                "clk_sec": 300.0 * tr,
                "think_time_sec": tt,
                "time_ratio": tr,
                "is_low_time": int(tr < 0.1),
                "is_bot": is_bot,
                "eval_cp": ev,
                "source": source,
                "split": "train",
            }
        )
    return rows


def _make_synthetic_dataset() -> pd.DataFrame:
    rows: list[dict] = []
    seed = 1
    # Build 6 hub BOTs + leaf BOT opponents forming connected BOT-vs-BOT components across bands.
    bands = list(ELO_BAND_ORDER)
    for h in range(12):
        hub = f"hub_bot_{h}"
        band = bands[h % len(bands)]
        for k in range(4):
            opp = f"hub_bot_{(h + 1) % 12}" if k == 0 else f"leaf_bot_{h}_{k}"
            rows.extend(
                _make_move_rows(
                    f"BG_{h}_{k}",
                    hub,
                    opp,
                    1,
                    1,
                    elo_band=band,
                    source="lichess_api",
                    seed=seed,
                )
            )
            seed += 1
    # Add BOT-vs-human games.
    for h in range(6):
        band = bands[h % len(bands)]
        rows.extend(
            _make_move_rows(
                f"BH_{h}",
                f"hub_bot_{h}",
                f"hum_vs_bot_{h}",
                1,
                0,
                elo_band=band,
                source="lichess_api" if h % 2 == 0 else "local_pgn_zst",
                seed=seed,
            )
        )
        seed += 1
    # Add human-only games across all Elo bands and both sources.
    for i in range(60):
        band = bands[i % len(bands)]
        src = "lichess_api" if i % 4 == 0 else "local_pgn_zst"
        rows.extend(
            _make_move_rows(
                f"HG_{i}",
                f"hum_w_{i}",
                f"hum_b_{i}",
                0,
                0,
                elo_band=band,
                source=src,
                seed=seed,
            )
        )
        seed += 1
    return pd.DataFrame(rows)


def test_split_zero_bot_overlap_synthetic():
    df = _make_synthetic_dataset()
    tr, va, te, meta = split_zero_bot_overlap(df, test_size=0.20, val_size=0.20, hub_min_pg=3, random_state=42)

    assert len(tr) > 0 and len(va) > 0 and len(te) > 0
    assert meta["n_bot_games_kept"] + meta["n_bridge_games_dropped"] == meta["n_bot_games_total"]

    for a, b in ((tr, va), (tr, te), (va, te)):
        assert set(a["game_id"]).isdisjoint(b["game_id"])
        a_bots = set(a.loc[a["is_bot"] == 1, "player_username"])
        b_bots = set(b.loc[b["is_bot"] == 1, "player_username"])
        assert a_bots.isdisjoint(b_bots)

    tr_pg, _ = aggregate_v2_player_games(tr, min_ply=11)
    va_pg, _ = aggregate_v2_player_games(va, min_ply=11)
    te_pg, _ = aggregate_v2_player_games(te, min_ply=11)
    ov_df, bal_df = build_split_verification_table(tr_pg, va_pg, te_pg)
    assert (ov_df["game_id_overlap"] == 0).all()
    assert (ov_df["bot_username_overlap"] == 0).all()
    assert not bal_df.empty


def test_split_zero_bot_overlap_real_eval_subset():
    parquet_path = REPO_ROOT / "data" / "processed" / "eval_subset.parquet"
    if not parquet_path.exists():
        pytest.skip("eval_subset.parquet not present locally.")

    raw = pd.read_parquet(parquet_path)
    tr, va, te, meta = split_zero_bot_overlap(raw, test_size=0.20, val_size=0.20, hub_min_pg=4, random_state=42)

    assert meta["n_bot_games_kept"] + meta["n_bridge_games_dropped"] == meta["n_bot_games_total"]
    for a, b in ((tr, va), (tr, te), (va, te)):
        assert set(a["game_id"]).isdisjoint(b["game_id"])
        a_bots = set(a.loc[a["is_bot"] == 1, "player_username"])
        b_bots = set(b.loc[b["is_bot"] == 1, "player_username"])
        assert a_bots.isdisjoint(b_bots)

    for part in (tr, va, te):
        pg, _ = aggregate_v2_player_games(part, min_ply=11)
        assert set(ELO_BAND_ORDER).issubset(set(pg["elo_band"].unique()))
        assert (pg["is_bot"] == 1).sum() >= 20


def test_source_confound_audit_tuning_calibration_and_artifact_roundtrip(tmp_path):
    df = _make_synthetic_dataset()
    tr, va, _, _ = split_zero_bot_overlap(df, test_size=0.20, val_size=0.20, hub_min_pg=3, random_state=42)
    tr_pg, _ = aggregate_v2_player_games(tr, min_ply=11)
    va_pg, va_moves = aggregate_v2_player_games(va, min_ply=11)

    fast_grid = [
        {"max_depth": 2, "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "learning_rate": 0.1, "reg_lambda": 1.0, "n_estimators": 20},
        {"max_depth": 3, "min_child_weight": 2, "subsample": 0.9, "colsample_bytree": 0.8, "learning_rate": 0.1, "reg_lambda": 3.0, "n_estimators": 20},
    ]
    best_params, cv_df = tune_xgb_group_cv(tr_pg, param_candidates=fast_grid, n_splits=3, random_state=42)
    assert len(cv_df) == 2
    assert "oof_pr_auc" in cv_df.columns
    assert "selection_score" in cv_df.columns

    fit_bundle = fit_uncalibrated_and_calibrated_v2(tr_pg, best_params, n_splits=3, random_state=42)
    val_prob_cal = fit_bundle["calibrated_model"].predict_proba(va_pg)[:, 1]
    assert np.isfinite(val_prob_cal).all()
    assert ((val_prob_cal >= 0.0) & (val_prob_cal <= 1.0)).all()

    audit = run_source_confound_audit(tr_pg, va_pg, val_prob_cal, threshold=0.5, random_state=42)
    assert not audit["source_slices_df"].empty
    assert "probe_humans" in audit and "roc_auc" in audit["probe_humans"]

    out_path = save_v2_detector_artifact(
        tmp_path / "test_v2.joblib",
        calibrated_model=fit_bundle["calibrated_model"],
        ipr_normalizer=fit_bundle["ipr_normalizer"],
        timing_ref=fit_bundle["timing_ref"],
        threshold=0.75,
        best_params=best_params,
        metadata={"note": "unit test"},
    )
    loaded = load_v2_detector_artifact(out_path)
    assert loaded["threshold"] == pytest.approx(0.75)
    assert loaded["feature_names"] == list(COMBINED_FEATURES)
    assert not (set(FORMAT_METADATA_COLS) & set(loaded["feature_names"]))

    scored = score_player_games(loaded, va_pg.head(3))
    assert len(scored) == 3
    assert np.allclose(scored["bot_score"].to_numpy(), val_prob_cal[:3])

    report = format_game_report(
        pg_row=va_pg.iloc[0],
        moves_df=va_moves,
        score=float(scored.loc[0, "bot_score"]),
        threshold=float(loaded["threshold"]),
        ipr_normalizer=loaded["ipr_normalizer"],
        timing_ref=loaded["timing_reference"],
        top_k_moves=3,
    )
    assert "PLAYER-GAME DIAGNOSTIC REPORT" in report


def test_exported_v2_artifact_loads_and_scores_sample_game():
    artifact_path = REPO_ROOT / "models" / "v2_ipr_detector.joblib"
    parquet_path = REPO_ROOT / "data" / "processed" / "eval_subset.parquet"
    if not artifact_path.exists() or not parquet_path.exists():
        pytest.skip("Exported artifact or eval_subset.parquet not present yet.")

    artifact = load_v2_detector_artifact(artifact_path)
    assert len(artifact["feature_names"]) == 25
    assert not (set(FORMAT_METADATA_COLS) & set(artifact["feature_names"]))
    assert 0.0 < float(artifact["threshold"]) < 1.0
    assert set(ELO_BAND_ORDER).issubset(set(artifact["elo_band_baseline_stats"].keys()))

    # Load one real game from eval_subset.parquet and score both sides end-to-end.
    raw = pd.read_parquet(parquet_path)
    sample_gid = raw["game_id"].iloc[0]
    sample_game = raw[raw["game_id"] == sample_gid].copy()
    sample_pg, sample_moves = aggregate_v2_player_games(sample_game, min_ply=11)
    assert not sample_pg.empty

    scored = score_player_games(artifact, sample_pg)
    assert len(scored) == len(sample_pg)
    assert np.isfinite(scored["bot_score"]).all()
    assert ((scored["bot_score"] >= 0.0) & (scored["bot_score"] <= 1.0)).all()
    assert scored["is_flagged"].dtype == bool

    # Verify diagnostic readout works cleanly from the reloaded artifact alone.
    report = format_game_report(
        pg_row=sample_pg.iloc[0],
        moves_df=sample_moves,
        score=float(scored.loc[0, "bot_score"]),
        threshold=float(artifact["threshold"]),
        ipr_normalizer=artifact["ipr_normalizer"],
        timing_ref=artifact["timing_reference"],
        top_k_moves=3,
    )
    assert "Signal 1 — Behavioral Timing Cadence" in report
    assert "Signal 2 — IPR-Inspired Move Quality" in report
