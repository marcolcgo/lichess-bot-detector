"""Unit tests for v2.5 signature features (src/v25_features.py),
multi-game account rollup (src/v25_rollup.py), and exported artifact parity.
"""

from pathlib import Path
import sys

import chess
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.v2_features import FORMAT_METADATA_COLS, aggregate_v2_player_games  # noqa: E402
from src.v25_features import (  # noqa: E402
    INVERSE_COMPLEXITY_Z_FEATURES,
    V25_COMBINED_FEATURES,
    MaiaDivergenceScorer,
    aggregate_v25_player_games,
    build_v25_preprocessor,
    compute_inverse_complexity_timing,
    encode_fen_to_lc0_planes,
    format_game_report,
    load_v25_detector_artifact,
    reconstruct_fens_from_uci,
    score_v25_player_games,
    select_top_k_critical_moves,
    softmax_legal_policy,
    uci_to_lc0_policy_index,
)
from src.v25_rollup import (  # noqa: E402
    aggregate_account_scores,
    evaluate_fixed_n_panel_rollup,
    evaluate_observed_rollup_across_n,
    format_account_report,
    render_rollup_svg_charts,
    tune_rollup_damping_on_val,
    tune_rollup_threshold_at_2500_fpr,
)


def _make_move_game_with_uci(
    game_id: str,
    white_user: str = "w_user",
    black_user: str = "b_user",
    white_is_bot: int = 0,
    black_is_bot: int = 0,
    elo_band: str = "1500-2000",
    source: str = "local_pgn_zst",
    evals: list[float] | None = None,
    think_times: list[float] | None = None,
) -> pd.DataFrame:
    """Create a legal 16-ply game with UCI moves, evals, and think times."""
    uci_line = [
        "e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6",
        "e1g1", "f8e7", "f1e1", "b7b5", "a4b3", "d7d6", "c2c3", "e8g8",
    ]
    rows = []
    for i, uci in enumerate(uci_line):
        ply = i + 1
        is_white = int(ply % 2 == 1)
        ev = evals[i] if evals is not None else 0.1 * ((-1) ** i)
        tt = think_times[i] if think_times is not None else 3.0
        rows.append(
            {
                "game_id": game_id,
                "ply": ply,
                "is_white": is_white,
                "player_elo": 1750.0,
                "opponent_elo": 1750.0,
                "elo_diff": 0.0,
                "elo_band": elo_band,
                "player_username": white_user if is_white else black_user,
                "clk_sec": 300.0 - ply * 3.0,
                "think_time_sec": tt,
                "time_ratio": max(0.1, 1.0 - ply * 0.03),
                "is_low_time": 0,
                "is_bot": white_is_bot if is_white else black_is_bot,
                "eval_cp": ev,
                "move_uci": uci,
                "source": source,
                "split": "train",
                "base_sec": 300.0,
                "inc_sec": 3.0,
                "time_control_cat": "blitz",
            }
        )
    return pd.DataFrame(rows)


def test_inverse_complexity_timing_exact_values_and_no_imputation():
    # Craft evals so White's post-opening moves (ply 11, 13, 15) are:
    # - ply 11: prev_eval (ply 10) = 1.0, prev2_eval (ply 9) = 0.0 -> |dEval| = 100 cp (>= 50, |prev|<=3) => SHARP CRIT
    # - ply 13: prev_eval (ply 12) = 1.05, prev2_eval (ply 11) = 1.0 -> |dEval| = 5 cp (<= 15) => TRIVIAL
    # - ply 15: prev_eval (ply 14) = 0.0, prev2_eval (ply 13) = 1.0 -> |dEval| = 100 cp (>= 50, |prev|<=3) => SHARP CRIT
    evals = [0.0] * 8 + [0.0, 1.0, 1.0, 1.05, 1.0, 0.0, 0.0, 0.0]
    # White think times: ply 11 = 1.0s (<2s), ply 13 = 7.5s (trivial), ply 15 = 3.0s (>=2s)
    # => frac_sharp_crit_under_2s = 1/2 = 0.5
    # => median(trivial) = 7.5, median(sharp_crit) = 2.0
    # => ratio = (7.5 + 0.5) / (2.0 + 0.5) = 8.0 / 2.5 = 3.2
    tts = [5.0] * 16
    tts[10] = 1.0  # ply 11
    tts[12] = 7.5  # ply 13
    tts[14] = 3.0  # ply 15

    df = _make_move_game_with_uci("IC1", evals=evals, think_times=tts)
    pg_df, post_moves = aggregate_v2_player_games(df, min_ply=11)
    ic_df = compute_inverse_complexity_timing(post_moves, fast_sec=2.0, smooth_eps=0.5)

    w = ic_df[(ic_df["game_id"] == "IC1") & (ic_df["color"] == "white")].iloc[0]
    assert w["n_sharp_crit_moves"] == 2
    assert w["n_trivial_forced_moves"] == 1
    assert w["frac_sharp_crit_under_2s"] == pytest.approx(0.5)
    assert w["trivial_vs_crit_time_ratio"] == pytest.approx(3.2)

    # All-decided game (|eval| > 3.0) has 0 sharp/critical moves -> NaN (never imputed).
    dec_df = _make_move_game_with_uci("DEC", evals=[5.0] * 16, think_times=[2.0] * 16)
    _, dec_post = aggregate_v2_player_games(dec_df, min_ply=11)
    dec_ic = compute_inverse_complexity_timing(dec_post)
    assert dec_ic["frac_sharp_crit_under_2s"].isna().all()
    assert dec_ic["trivial_vs_crit_time_ratio"].isna().all()


def test_lc0_encoding_policy_indexing_and_fen_reconstruction():
    board = chess.Board()
    planes = encode_fen_to_lc0_planes(board)
    assert planes.shape == (1, 112, 8, 8)
    assert planes.dtype == np.float32
    assert np.isfinite(planes).all()
    assert planes[0, 111].min() == pytest.approx(1.0)  # all-ones plane

    # Every legal move from a rich position (including Black turn) maps into [0, 1858).
    for fen in (
        chess.STARTING_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    ):
        b = chess.Board(fen)
        logits = np.zeros(1858, dtype=np.float32)
        dist = softmax_legal_policy(logits, b)
        assert len(dist) == b.legal_moves.count()
        assert sum(dist.values()) == pytest.approx(1.0)
        for mv in b.legal_moves:
            idx = uci_to_lc0_policy_index(mv, b.turn)
            assert 0 <= idx < 1858

    # Underpromotion stays distinct from queen promotion.
    promo_board = chess.Board("8/P7/8/8/8/8/8/4K2k w - - 0 1")
    idx_q = uci_to_lc0_policy_index(chess.Move.from_uci("a7a8q"), chess.WHITE)
    idx_n = uci_to_lc0_policy_index(chess.Move.from_uci("a7a8n"), chess.WHITE)
    assert idx_q != idx_n

    # FEN reconstruction replays exact legal board states.
    df = _make_move_game_with_uci("FEN1")
    fens = reconstruct_fens_from_uci(df)
    assert fens.iloc[0] == chess.STARTING_FEN
    assert fens.notna().all()
    assert "e4" not in fens.iloc[1] and " b " in fens.iloc[1]


def test_maia_scorer_top5_cache_and_source_leakage_guard(tmp_path):
    # Eval sequence with sharp critical moves after ply 10.
    evals = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 0.8, 1.8, 1.8, 0.5, 0.5, 0.5]
    df = _make_move_game_with_uci("M1", white_user="maia1", white_is_bot=1, evals=evals)

    # Injected deterministic policy returning 0.05 (inhuman!) for ply 11 move f1e1, 0.60 otherwise.
    def fake_policy(fen: str, elo_band: str) -> dict[str, float]:
        return {"f1e1": 0.05, "a4b3": 0.60, "c2c3": 0.40}

    cache_path = tmp_path / "maia_cache.parquet"
    scorer = MaiaDivergenceScorer(
        weights_dir=tmp_path / "no_weights",
        cache_path=cache_path,
        policy_fn=fake_policy,
        inhuman_prob_thr=0.10,
        inhuman_cpl_thr=10.0,
        top_k=5,
    )

    pg_df, post_moves, status = aggregate_v25_player_games(df, min_ply=11, maia_scorer=scorer)
    assert status["available"] is True
    assert not (set(FORMAT_METADATA_COLS) & set(pg_df.columns))
    assert bool(pg_df.loc[pg_df["color"] == "white", "is_human_mimic_bot"].iloc[0]) is True

    w_row = pg_df[pg_df["color"] == "white"].iloc[0]
    assert w_row["maia_inhuman_count"] == pytest.approx(1.0)
    assert w_row["n_maia_scored"] == 3
    assert w_row["maia_inhuman_rate"] == pytest.approx(1.0 / 3.0)
    assert w_row["maia_mean_prob"] == pytest.approx((0.05 + 0.60 + 0.40) / 3.0)

    # Save and reload cache to verify all 3 finite White moves hit disk cache (Black moves weren't in fake_policy -> NaN, not cached).
    saved = scorer.save_cache()
    assert saved is not None and saved.exists()
    scorer2 = MaiaDivergenceScorer(cache_path=cache_path, policy_fn=fake_policy)
    pg_df2, _, status2 = aggregate_v25_player_games(df, min_ply=11, maia_scorer=scorer2)
    assert status2["cache_hits"] == 3
    w_row2 = pg_df2[pg_df2["color"] == "white"].iloc[0]
    assert w_row2["maia_mean_prob"] == pytest.approx(w_row["maia_mean_prob"])

    # Source-missingness leakage guard: if one source has move_uci and another doesn't -> all NaN!
    df_api = _make_move_game_with_uci("M_API", source="lichess_api", evals=evals)
    df_loc = _make_move_game_with_uci("M_LOC", source="local_pgn_zst", evals=evals)
    df_loc["move_uci"] = None
    asym = pd.concat([df_api, df_loc], ignore_index=True)
    asym_pg, _, asym_status = aggregate_v25_player_games(
        asym, min_ply=11, maia_scorer=MaiaDivergenceScorer(cache_path=None, policy_fn=fake_policy)
    )
    assert asym_status["available"] is False
    assert "asymmetric" in asym_status["reason"]
    assert asym_pg["maia_mean_prob"].isna().all()


def test_top_k_critical_moves_limits_to_five():
    rows = []
    for k in range(8):
        ply = 11 + 2 * k
        rows.append(
            {
                "game_id": "G",
                "color": "white",
                "ply": ply,
                "is_critical": True,
                "cpl_cp": 5.0,
                "prev_eval": 0.2,
                "prev_eval_delta_cp": 20.0 + 10.0 * k,
            }
        )
    top5 = select_top_k_critical_moves(pd.DataFrame(rows), top_k=5)
    assert len(top5) == 5
    # Highest leverage (largest prev_eval_delta_cp) comes first.
    assert top5["prev_eval_delta_cp"].iloc[0] == pytest.approx(90.0)


def test_account_rollup_bayesian_identity_and_evaluation():
    prior = 0.10
    # Single game identity: N=1 account_prob matches single-game score after clipping.
    single = pd.DataFrame(
        [{"game_id": "g1", "player_username": "u1", "bot_score": 0.42, "is_bot": 1, "elo_band": "2000-2500"}]
    )
    r1 = aggregate_account_scores(single, prior_prob=prior, max_games=1)
    assert r1.loc[0, "account_prob"] == pytest.approx(0.42, abs=1e-6)

    # Repeated moderate-suspicion games (0.35 > prior 0.10) push BOT account probability upward.
    rows = []
    for i in range(5):
        rows.append(
            {"game_id": f"b_{i}", "player_username": "bot_rep", "bot_score": 0.35, "is_bot": 1, "elo_band": "2500+", "is_human_mimic_bot": False}
        )
        rows.append(
            {"game_id": f"m_{i}", "player_username": "maia1", "bot_score": 0.25, "is_bot": 1, "elo_band": "1500-2000", "is_human_mimic_bot": True}
        )
        rows.append(
            {"game_id": f"h_{i}", "player_username": "hum_rep", "bot_score": 0.03, "is_bot": 0, "elo_band": "2500+", "is_human_mimic_bot": False}
        )
    df = pd.DataFrame(rows)
    r5 = aggregate_account_scores(df, prior_prob=prior, max_games=5)
    bot_p = float(r5.loc[r5["player_username"] == "bot_rep", "account_prob"].iloc[0])
    hum_p = float(r5.loc[r5["player_username"] == "hum_rep", "account_prob"].iloc[0])
    assert bot_p > 0.90
    assert hum_p < 0.005

    # Val/test rollup evaluation supports excl_mimic slicing and produces valid SVG markup.
    thr, val_fpr, val_rec = tune_rollup_threshold_at_2500_fpr(r5, target_fpr=0.01)
    assert val_fpr <= 0.01
    assert val_rec == pytest.approx(1.0)
    assert thr > hum_p

    obs_df = evaluate_observed_rollup_across_n(
        df, df, prior_prob=prior, n_values=(1, 3, 5), model_label="test", exclude_mimic_bots=True
    )
    assert len(obs_df) == 3
    assert (obs_df["n_bot_users"] == 1).all()  # maia1 excluded

    panel_df = evaluate_fixed_n_panel_rollup(
        df, df, prior_prob=prior, n_values=(1, 3), n_repeats=10, model_label="v2.5", random_state=42
    )
    assert len(panel_df) == 2
    svg = render_rollup_svg_charts(panel_df)
    assert svg.startswith("<svg ") and svg.endswith("</svg>")

    # Val-only damping sweep returns alpha in [0.3, 1.0].
    best_alpha, alpha_df = tune_rollup_damping_on_val(
        df, prior_prob=prior, alpha_grid=(0.3, 0.5, 0.7, 1.0), n_values=(3, 5)
    )
    assert 0.3 <= best_alpha <= 1.0
    assert len(alpha_df) == 4


def test_elo_normalized_inv_complexity_and_diagnostic_reports():
    # Verify ColumnTransformer emits Elo-band human z-scores for inverse-complexity timing
    # without imputing NaNs and fitting strictly on human rows (y == 0).
    evals = [0.0] * 8 + [0.0, 1.0, 1.0, 1.05, 1.0, 0.0, 0.0, 0.0]
    games = [
        _make_move_game_with_uci("G1", white_user="h1", black_user="h2", elo_band="2500+", evals=evals, think_times=[1.0] * 16),
        _make_move_game_with_uci("G2", white_user="h3", black_user="h4", elo_band="2500+", evals=evals, think_times=[2.5] * 16),
        _make_move_game_with_uci("G3", white_user="b1", black_user="h5", white_is_bot=1, elo_band="2500+", evals=evals, think_times=[0.5] * 16),
    ]
    moves_df = pd.concat(games, ignore_index=True)
    pg_df, post_moves, _ = aggregate_v25_player_games(
        moves_df, min_ply=11, maia_scorer=MaiaDivergenceScorer(cache_path=None, policy_fn=lambda f, b: {"f1e1": 0.05})
    )
    ct = build_v25_preprocessor(include_maia=True)
    X_tr = ct.fit_transform(pg_df, pg_df["is_bot"].to_numpy())
    assert list(X_tr.columns) == list(V25_COMBINED_FEATURES)
    for zc in INVERSE_COMPLEXITY_Z_FEATURES:
        assert zc in X_tr.columns

    ipr_norm = ct.named_transformers_["ipr"]
    inv_norm = ct.named_transformers_["inv_complexity_z"]
    tref = {"__global__": {"think_time_entropy": 2.0, "think_time_lag1_autocorr": 0.05, "complexity_time_corr": 0.1, "think_time_median": 2.0, "frac_moves_under_1s": 0.1, "clock_pressure_shift": -0.5}}

    # Check v2.5 game report includes all three signals.
    g_rep = format_game_report(
        pg_row=pg_df.iloc[0],
        moves_df=post_moves,
        score=0.85,
        threshold=0.60,
        ipr_normalizer=ipr_norm,
        timing_ref=tref,
        inv_complexity_normalizer=inv_norm,
        top_k_moves=2,
    )
    assert "Signal 1" in g_rep and "Signal 2" in g_rep and "Signal 3" in g_rep
    assert "Sharp/crit <2s frac (Elo z)" in g_rep

    # Check v2.5 account report includes all three signals and per-game breakdown.
    pg_scored = pg_df.copy()
    pg_scored["bot_score"] = 0.80
    a_rep = format_account_report(
        username="b1",
        user_pg_df=pg_scored,
        moves_df=post_moves,
        prior_prob=0.10,
        damping_alpha=0.70,
        account_threshold=0.40,
        ipr_normalizer=ipr_norm,
        timing_ref=tref,
        inv_complexity_normalizer=inv_norm,
        max_games=5,
        top_k_moves=2,
    )
    assert "v2.5 ACCOUNT-LEVEL DIAGNOSTIC REPORT | b1" in a_rep
    assert "Signal 1" in a_rep and "Signal 2" in a_rep and "Signal 3" in a_rep
    assert "alpha=0.70" in a_rep


def test_exported_v25_artifact_roundtrip():
    art_path = REPO_ROOT / "models" / "v25_ipr_detector.joblib"
    v25_parquet = REPO_ROOT / "data" / "processed" / "eval_subset_v25.parquet"
    parquet_path = v25_parquet if v25_parquet.exists() else (REPO_ROOT / "data" / "processed" / "eval_subset.parquet")
    if not art_path.exists() or not parquet_path.exists():
        pytest.skip("models/v25_ipr_detector.joblib or eval_subset parquet not present yet.")

    art = load_v25_detector_artifact(art_path)
    assert art["artifact_version"] == "v2.5"
    assert art["feature_names"] == list(V25_COMBINED_FEATURES)
    assert not (set(FORMAT_METADATA_COLS) & set(art["feature_names"]))
    assert 0.0 < float(art["prior_bot_rate"]) < 1.0
    assert 0.3 <= float(art["damping_alpha"]) <= 1.0
    assert "inv_complexity_normalizer" in art and "maia_config" in art
    assert {1, 3, 5, 10}.issubset(set(art["account_rollup_thresholds"].keys()))

    raw = pd.read_parquet(parquet_path)
    sample_gid = raw["game_id"].iloc[0]
    sample_game = raw[raw["game_id"] == sample_gid].copy()
    sample_pg, _, _ = aggregate_v25_player_games(sample_game, min_ply=11)
    scored = score_v25_player_games(art, sample_pg)
    assert len(scored) == len(sample_pg)
    assert np.isfinite(scored["bot_score"]).all()
    assert ((scored["bot_score"] >= 0.0) & (scored["bot_score"] <= 1.0)).all()
