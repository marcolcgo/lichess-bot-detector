"""Tests for v2.5 Chess.com ingestion, optional Stockfish enrichment,
piecewise Elo mapping, calibration hooks, sensitivity checks, clickable move
board state selection, jargon-free Tab 1 copy, CLI --chesscom, and schema invariance.
"""

from __future__ import annotations

from pathlib import Path
import re
import sys
from unittest.mock import MagicMock, patch

import chess
import chess.engine
import numpy as np
import pandas as pd
import pytest
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.chesscom_client import (  # noqa: E402
    CHESSCOM_USER_AGENT,
    ChessComAPIError,
    enrich_pgn_with_stockfish,
    fetch_chesscom_games,
)
from src.cli import main as cli_main  # noqa: E402
from src.elo_mapping import (  # noqa: E402
    CHESSCOM_TO_LICHESS_ANCHORS,
    HELD_OUT_SENSITIVITY_SUMMARY,
    LIMITED_EVAL_BADGE_TEXT,
    OOD_BADGE_TEXT,
    build_peer_context,
    evaluate_elo_offset_sensitivity,
    fit_user_domain_calibrator,
    fit_user_elo_mapping,
    format_rating_pill,
    map_chesscom_to_lichess_elo,
)
from src.preprocessing import parse_time_control  # noqa: E402
from src.v25_explainer import (  # noqa: E402
    build_plain_english_report,
    select_board_move_state,
)
from src.v25_features import (  # noqa: E402
    REQUIRED_V25_ARTIFACT_KEYS,
    V25_COMBINED_FEATURES,
)
from src.v25_inference import (  # noqa: E402
    DEFAULT_ARTIFACT_PATH,
    analyze_pgn_text,
    build_live_maia_scorer,
    load_v25_bundle,
    parse_pgn_text,
)
from src.v25_samples import SAMPLE_DEMOS  # noqa: E402

# Realistic Chess.com PGN export: plain numeric TimeControl ("180"), Link URL,
# %clk with fractional seconds, and ZERO %eval tags.
_CHESSCOM_CLK_ONLY_PGN = """[Event "Live Chess"]
[Site "Chess.com"]
[Date "2026.12.20"]
[White "CcPlayerOne"]
[Black "CcOpponent"]
[Result "1-0"]
[WhiteElo "1450"]
[BlackElo "1440"]
[TimeControl "180"]
[Link "https://www.chess.com/game/live/123456789"]

1. e4 { [%clk 0:02:59.9] } 1... d5 { [%clk 0:02:59.1] }
2. exd5 { [%clk 0:02:57.5] } 2... Qxd5 { [%clk 0:02:56.8] }
3. Nc3 { [%clk 0:02:55.0] } 3... Qa5 { [%clk 0:02:53.0] }
4. d4 { [%clk 0:02:51.0] } 4... Nf6 { [%clk 0:02:49.5] }
5. Nf3 { [%clk 0:02:47.0] } 5... c6 { [%clk 0:02:44.0] }
6. Bc4 { [%clk 0:02:41.0] } 6... Bf5 { [%clk 0:02:38.5] }
7. Bd2 { [%clk 0:02:36.0] } 7... e6 { [%clk 0:02:34.0] }
8. Nd5 { [%clk 0:02:30.0] } 8... Qd8 { [%clk 0:02:27.0] } 1-0"""

# Realistic ~1405 Chess.com Rapid game (10+0, zero %eval tags) reaching middlegame,
# endgame (ply > 60), a 45s deep think, and <30s time trouble for White.
_CHESSCOM_1405_RAPID_PGN = """[Event "Live Chess"]
[Site "Chess.com"]
[Date "2026.12.24"]
[White "RapidPlayer1405"]
[Black "RapidOpp1410"]
[Result "1-0"]
[WhiteElo "1405"]
[BlackElo "1410"]
[TimeControl "600"]
[Link "https://www.chess.com/game/live/999140500"]

1. e4 { [%clk 0:09:58] } 1... e5 { [%clk 0:09:57] }
2. Nf3 { [%clk 0:09:54] } 2... Nc6 { [%clk 0:09:53] }
3. Bc4 { [%clk 0:09:50] } 3... Bc5 { [%clk 0:09:49] }
4. c3 { [%clk 0:09:45] } 4... Nf6 { [%clk 0:09:43] }
5. d3 { [%clk 0:09:38] } 5... d6 { [%clk 0:09:36] }
6. O-O { [%clk 0:09:31] } 6... O-O { [%clk 0:09:28] }
7. Bb3 { [%clk 0:09:20] } 7... a6 { [%clk 0:09:18] }
8. Nbd2 { [%clk 0:09:10] } 8... Ba7 { [%clk 0:09:06] }
9. Re1 { [%clk 0:08:52] } 9... h6 { [%clk 0:08:50] }
10. Nf1 { [%clk 0:08:30] } 10... Re8 { [%clk 0:08:28] }
11. Ng3 { [%clk 0:08:08] } 11... Be6 { [%clk 0:08:02] }
12. h3 { [%clk 0:07:45] } 12... Qd7 { [%clk 0:07:40] }
13. Nh4 { [%clk 0:07:15] } 13... d5 { [%clk 0:07:12] }
14. Qf3 { [%clk 0:06:30] } 14... Rad8 { [%clk 0:06:40] }
15. Nhf5 { [%clk 0:06:00] } 15... dxe4 { [%clk 0:06:08] }
16. dxe4 { [%clk 0:05:38] } 16... Qd3 { [%clk 0:05:35] }
17. Be3 { [%clk 0:05:10] } 17... Bxe3 { [%clk 0:05:05] }
18. Rxe3 { [%clk 0:04:42] } 18... Qb5 { [%clk 0:04:30] }
19. Nxh6+ { [%clk 0:04:08] } 19... Kf8 { [%clk 0:04:02] }
20. Nhf5 { [%clk 0:03:45] } 20... Bxb3 { [%clk 0:03:35] }
21. axb3 { [%clk 0:03:20] } 21... Qxb3 { [%clk 0:03:10] }
22. Nxg7 { [%clk 0:02:50] } 22... Kxg7 { [%clk 0:02:45] }
23. Nf5+ { [%clk 0:02:30] } 23... Kf8 { [%clk 0:02:20] }
24. Qg3 { [%clk 0:02:05] } 24... Rd1+ { [%clk 0:02:00] }
25. Rxd1 { [%clk 0:01:48] } 25... Qxd1+ { [%clk 0:01:45] }
26. Kh2 { [%clk 0:01:30] } 26... Rd8 { [%clk 0:01:20] }
27. Qg7+ { [%clk 0:01:12] } 27... Ke8 { [%clk 0:01:05] }
28. Qxf6 { [%clk 0:00:55] } 28... Qh5 { [%clk 0:00:48] }
29. Ng7+ { [%clk 0:00:38] } 29... Kf8 { [%clk 0:00:35] }
30. Nxh5 { [%clk 0:00:26] } 30... Rd6 { [%clk 0:00:24] }
31. Qh8+ { [%clk 0:00:20] } 31... Ke7 { [%clk 0:00:18] }
32. Ng3 { [%clk 0:00:14] } 32... Rd8 { [%clk 0:00:12] }
33. Nf5+ { [%clk 0:00:09] } 33... Kd7 { [%clk 0:00:08] } 1-0"""

# Forbidden statistical jargon that must NEVER appear on Tab 1.
_TAB1_FORBIDDEN_RE = re.compile(
    r"\b(?:z-scores?|entropy|lag-1|autocorr(?:elation)?|log-odds|logit|"
    r"calibration|calibrated|platt|brier|ece|centipawns?|cpl|ipr|bayesian)\b",
    re.IGNORECASE,
)


@pytest.fixture(scope="module")
def bundle():
    return load_v25_bundle(DEFAULT_ARTIFACT_PATH)


@pytest.fixture(scope="module")
def live_maia():
    scorer, _ = build_live_maia_scorer(auto_download=False)
    return scorer


def _mock_response(status_code: int = 200, json_data: dict | None = None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data if json_data is not None else {}
    return resp


# ---------------------------------------------------------------------------
# 1. Chess.com API Mocking & PGN Compatibility Tests
# ---------------------------------------------------------------------------


def test_parse_time_control_chesscom_numeric_and_daily():
    assert parse_time_control("180") == (180.0, 0.0, "blitz")
    assert parse_time_control("60") == (60.0, 0.0, "bullet")
    assert parse_time_control("600") == (600.0, 0.0, "rapid")
    assert parse_time_control("1800") == (1800.0, 0.0, "classical")
    base, inc, cat = parse_time_control("1/86400")
    assert np.isnan(base) and np.isnan(inc) and cat == "other"


def test_fetch_chesscom_games_error_handling_and_headers():
    # Blank / invalid usernames fail before making any HTTP calls.
    with pytest.raises(ChessComAPIError):
        fetch_chesscom_games("   ")
    with pytest.raises(ChessComAPIError):
        fetch_chesscom_games("bad user/name!")
    with pytest.raises(ValueError):
        fetch_chesscom_games("validuser", time_control="hyperbullet")

    # 404 on archives endpoint.
    sess_404 = MagicMock(spec=requests.Session)
    sess_404.get.return_value = _mock_response(404)
    with pytest.raises(ChessComAPIError) as exc_404:
        fetch_chesscom_games("NoSuchUser", session=sess_404)
    assert exc_404.value.status_code == 404
    called_url = sess_404.get.call_args.args[0]
    assert called_url == "https://api.chess.com/pub/player/nosuchuser/games/archives"
    assert sess_404.get.call_args.kwargs["headers"]["User-Agent"] == CHESSCOM_USER_AGENT

    # 429 on archives endpoint.
    sess_429 = MagicMock(spec=requests.Session)
    sess_429.get.return_value = _mock_response(429)
    with pytest.raises(ChessComAPIError) as exc_429:
        fetch_chesscom_games("RateLimited", session=sess_429)
    assert exc_429.value.is_rate_limit is True
    assert "429" in exc_429.value.user_message

    # Timeout on archives endpoint.
    sess_to = MagicMock(spec=requests.Session)
    sess_to.get.side_effect = requests.Timeout("timed out")
    with pytest.raises(ChessComAPIError) as exc_to:
        fetch_chesscom_games("SlowPlayer", session=sess_to)
    assert exc_to.value.is_timeout is True

    # Empty archives list.
    sess_empty = MagicMock(spec=requests.Session)
    sess_empty.get.return_value = _mock_response(200, {"archives": []})
    with pytest.raises(ChessComAPIError) as exc_empty:
        fetch_chesscom_games("BrandNew", session=sess_empty)
    assert exc_empty.value.is_empty is True

    # 429 on monthly endpoint propagates cleanly.
    sess_m429 = MagicMock(spec=requests.Session)
    sess_m429.get.side_effect = [
        _mock_response(200, {"archives": ["https://api.chess.com/pub/player/u/games/2026/12"]}),
        _mock_response(429),
    ]
    with pytest.raises(ChessComAPIError) as exc_m429:
        fetch_chesscom_games("u", session=sess_m429)
    assert exc_m429.value.is_rate_limit is True

    # Timeout on monthly endpoint propagates cleanly.
    sess_mto = MagicMock(spec=requests.Session)
    sess_mto.get.side_effect = [
        _mock_response(200, {"archives": ["https://api.chess.com/pub/player/u/games/2026/12"]}),
        requests.Timeout("slow archive"),
    ]
    with pytest.raises(ChessComAPIError) as exc_mto:
        fetch_chesscom_games("u", session=sess_mto)
    assert exc_mto.value.is_timeout is True


def test_fetch_chesscom_games_pagination_and_time_control_filter():
    sess = MagicMock(spec=requests.Session)
    sess.get.side_effect = [
        _mock_response(
            200,
            {
                "archives": [
                    "https://api.chess.com/pub/player/ccplayerone/games/2026/11",
                    "https://api.chess.com/pub/player/ccplayerone/games/2026/12",
                ]
            },
        ),
        _mock_response(
            200,
            {
                "games": [
                    {
                        "rules": "chess",
                        "time_class": "daily",
                        "time_control": "1/86400",
                        "pgn": _CHESSCOM_CLK_ONLY_PGN,
                    },
                    {
                        "rules": "chess960",
                        "time_class": "blitz",
                        "time_control": "180",
                        "pgn": _CHESSCOM_CLK_ONLY_PGN,
                    },
                    {
                        "rules": "chess",
                        "time_class": "rapid",
                        "time_control": "600",
                        "pgn": _CHESSCOM_CLK_ONLY_PGN,
                    },
                    {
                        "rules": "chess",
                        "time_class": "blitz",
                        "time_control": "180",
                        "url": "https://www.chess.com/game/live/123456789",
                        "white": {"username": "CcPlayerOne", "rating": 1450},
                        "black": {"username": "CcOpponent", "rating": 1440},
                        "rated": True,
                        "pgn": _CHESSCOM_CLK_ONLY_PGN,
                    },
                ]
            },
        ),
        _mock_response(
            200,
            {
                "games": [
                    {
                        "rules": "chess",
                        "time_class": "blitz",
                        "time_control": "180",
                        "url": "https://www.chess.com/game/live/987654321",
                        "white": {"username": "CcPlayerOne", "rating": 1460},
                        "black": {"username": "CcOpponent2", "rating": 1455},
                        "rated": True,
                        "pgn": _CHESSCOM_CLK_ONLY_PGN.replace("123456789", "987654321"),
                    }
                ]
            },
        ),
    ]

    payload = fetch_chesscom_games("CcPlayerOne", max_games=2, time_control="blitz", session=sess)
    assert payload["source"] == "chesscom"
    assert payload["archives_checked"] == 2
    assert payload["n_games"] == 2
    assert payload["n_games_with_clk"] == 2
    assert payload["n_games_with_eval"] == 0
    # Zero fabricated %eval tags.
    assert "%eval" not in payload["pgn_text"]


# ---------------------------------------------------------------------------
# 2. Missing %eval Handling & Optional Stockfish Enrichment Tests
# ---------------------------------------------------------------------------


def test_chesscom_missing_eval_keeps_clock_only_and_marks_experimental(bundle, live_maia):
    # Default strict mode rejects missing %eval.
    strict_res = parse_pgn_text(_CHESSCOM_CLK_ONLY_PGN, allow_missing_eval=False)
    assert strict_res["ok"] is False

    # Chess.com mode keeps %clk-only games, preserves NaN evals, and marks OOD + limited badges.
    res = analyze_pgn_text(
        _CHESSCOM_CLK_ONLY_PGN,
        bundle=bundle,
        maia_scorer=live_maia,
        target_username="CcPlayerOne",
        allow_missing_eval=True,
        source="chesscom",
    )
    assert res["ok"] is True
    assert res["elo_mapping"]["is_out_of_distribution"] is True
    assert res["elo_mapping"]["ood_badge"] == OOD_BADGE_TEXT
    assert res["elo_mapping"]["is_limited_eval"] is True
    assert res["elo_mapping"]["limited_eval_badge"] == LIMITED_EVAL_BADGE_TEXT
    assert res["elo_mapping"]["raw_mean_elo"] == pytest.approx(1450.0)
    assert res["elo_mapping"]["mapped_mean_elo"] > 1600.0
    assert res["top_game_id"] == "chesscom_123456789"
    # Verify think times were extracted properly from [TimeControl "180"]!
    assert np.isfinite(res["account_metrics"]["think_time_median"])
    assert np.isnan(res["account_metrics"]["crit_cpl_mean"])

    rep = build_plain_english_report(res, bundle)
    # Zero empty placeholder cards in clock-only mode.
    badges = [s["badge"] for s in rep["signals"]]
    assert "No Computer Eval" not in badges
    assert "Needs Computer Eval" not in badges
    assert rep["signals"][0]["key"] == "clock"
    assert rep["is_limited_eval"] is True
    assert "skipped because computer evaluations were missing" not in rep["explanation"].lower()

    # Positional Maia activates without %eval when weights are present.
    if rep["positional_maia"]["available"]:
        assert len(rep["signals"]) == 2
        assert rep["signals"][1]["title"] == "Human-Like Move Match (Maia)"
        assert rep["positional_maia"]["n_scored"] > 0
        assert rep["positional_maia"]["most_natural_moves"]
        assert rep["positional_maia"]["most_surprising_moves"]


def test_chesscom_1405_rapid_rating_display_deep_clock_and_offline_maia(bundle, live_maia, tmp_path):
    # Regression guard: raw 1405 Chess.com Rapid must map to ~1711 Lichess, never 1405 -> 1405.
    res = analyze_pgn_text(
        _CHESSCOM_1405_RAPID_PGN,
        bundle=bundle,
        maia_scorer=live_maia,
        target_username="RapidPlayer1405",
        allow_missing_eval=True,
        source="chesscom",
    )
    assert res["ok"] is True
    em = res["elo_mapping"]
    assert em["raw_mean_elo"] == pytest.approx(1405.0)
    assert round(em["mapped_mean_elo"]) == 1711
    assert round(res["mean_elo"]) == 1711

    rep = build_plain_english_report(res, bundle)
    assert rep["rating_display"] == "~1405 Chess.com → ~1711 est. Lichess"
    assert "1405 → ~1405" not in rep["rating_display"]
    assert format_rating_pill(em) == "~1405 Chess.com → ~1711 est. Lichess"

    p_ctx = build_peer_context(em, rep["elo_band_label"])
    assert "1405 Chess.com" in p_ctx["player_with_benchmark"]
    assert "1710 Lichess" in p_ctx["player_with_benchmark"]

    # Peer wording must NOT call a 1405 Chess.com player "a 1500–2000 player".
    joined_copy = " ".join(
        [rep["explanation"]]
        + [s["summary"] for s in rep["signals"]]
        + [s["peer_metric_label"] for s in rep["signals"]]
    )
    assert "1500–2000 player" not in joined_copy
    assert "1405 Chess.com" in rep["explanation"]
    assert "1710 Lichess" in rep["explanation"]
    assert "Rapid" in rep["signals"][0]["peer_metric_label"]

    # Deep clock-phase & time-trouble insights are populated.
    ci = rep["clock_insights"]
    assert ci["dominant_tc_cat"] == "rapid"
    assert ci["phases"]["opening"]["n_moves"] > 0
    assert ci["phases"]["middlegame"]["n_moves"] > 0
    assert ci["phases"]["endgame"]["n_moves"] > 0
    assert ci["time_trouble"]["n_low_time_moves"] >= 4
    assert ci["deepest_thinks"]
    assert ci["deepest_thinks"][0]["move_label"] == "14. Qf3"
    assert ci["deepest_thinks"][0]["think_time_sec"] == pytest.approx(45.0)

    # Per-game snapshot fields are populated.
    pg = rep["per_game"][0]
    assert pg["time_control_display"] == "10+0 Rapid"
    assert pg["opponent_elo"] == pytest.approx(1410.0)
    assert pg["player_result_label"] == "Win"
    assert pg["avg_think_sec"] > 0
    assert "14. Qf3" in pg["longest_think_label"]

    # Offline Maia in clock-only mode emits ONLY the active clock card (zero placeholders).
    empty_dir = tmp_path / "no_maia"
    empty_dir.mkdir()
    from src.v25_features import MaiaDivergenceScorer

    offline_res = analyze_pgn_text(
        _CHESSCOM_1405_RAPID_PGN,
        bundle=bundle,
        maia_scorer=MaiaDivergenceScorer(weights_dir=empty_dir, cache_path=None),
        target_username="RapidPlayer1405",
        allow_missing_eval=True,
        source="chesscom",
    )
    offline_rep = build_plain_english_report(offline_res, bundle)
    assert len(offline_rep["signals"]) == 1
    assert offline_rep["signals"][0]["key"] == "clock"
    assert offline_rep["positional_maia"]["available"] is False
    # Zero fabricated %eval tags across all moves.
    assert all(np.isnan(m["eval_cp"]) for m in offline_rep["game_moves_by_id"]["chesscom_999140500"])


def test_stockfish_enrichment_disabled_missing_and_mocked():
    # Disabled -> untouched.
    out_off, st_off = enrich_pgn_with_stockfish(_CHESSCOM_CLK_ONLY_PGN, enabled=False)
    assert out_off == _CHESSCOM_CLK_ONLY_PGN
    assert st_off["applied"] is False
    assert "%eval" not in out_off

    # Enabled with missing binary -> untouched, zero fabricated %eval tags.
    with patch("src.chesscom_client.find_stockfish_binary", return_value=None):
        out_miss, st_miss = enrich_pgn_with_stockfish(_CHESSCOM_CLK_ONLY_PGN, enabled=True)
    assert out_miss == _CHESSCOM_CLK_ONLY_PGN
    assert st_miss["applied"] is False
    assert "%eval" not in out_miss
    assert "not installed" in st_miss["message"].lower()

    # Enabled with mocked UCI engine -> adds real White-relative [%eval ...] while keeping [%clk ...].
    fake_engine = MagicMock()
    fake_engine.analyse.return_value = {
        "score": chess.engine.PovScore(chess.engine.Cp(35), chess.WHITE)
    }
    out_ok, st_ok = enrich_pgn_with_stockfish(
        _CHESSCOM_CLK_ONLY_PGN,
        enabled=True,
        max_plies_per_game=4,
        engine_factory=lambda: fake_engine,
    )
    assert st_ok["applied"] is True
    assert st_ok["moves_evaluated"] == 4
    assert "[%eval 0.35]" in out_ok
    assert "[%clk 0:02:59.9]" in out_ok
    fake_engine.quit.assert_called_once()


# ---------------------------------------------------------------------------
# 3. Elo-Mapper Monotonicity, Boundaries, Calibration Hook & Sensitivity
# ---------------------------------------------------------------------------


def test_elo_mapper_monotonic_piecewise_and_boundaries():
    grid = list(range(300, 3100, 50))
    for tc in CHESSCOM_TO_LICHESS_ANCHORS:
        mapped = [map_chesscom_to_lichess_elo(r, time_control=tc, source="chesscom")["mapped_elo"] for r in grid]
        # Strictly increasing across the full rating spectrum.
        assert all(b > a for a, b in zip(mapped, mapped[1:])), f"Non-monotonic for tc={tc}"

    # Offsets are NOT flat across ratings or time controls.
    off_blitz_1000 = map_chesscom_to_lichess_elo(1000, "blitz", "chesscom")["offset_applied"]
    off_blitz_2400 = map_chesscom_to_lichess_elo(2400, "blitz", "chesscom")["offset_applied"]
    off_rapid_1000 = map_chesscom_to_lichess_elo(1000, "rapid", "chesscom")["offset_applied"]
    assert off_blitz_1000 > off_blitz_2400 + 200
    assert off_rapid_1000 != off_blitz_1000

    # Band boundary + confidence tier + OOD badge checks (1230 blitz -> ~1505 Lichess).
    near = map_chesscom_to_lichess_elo(1230, "blitz", "chesscom")
    assert near["ood_badge"] == OOD_BADGE_TEXT
    assert near["is_out_of_distribution"] is True
    assert near["near_band_boundary"] is True
    assert near["confidence_tier"] == "low"
    assert near["raw_elo_band"] == "<1500"
    assert near["elo_band"] == "1500-2000"

    # Native Lichess rating is untouched with zero offset and no OOD badge.
    native = map_chesscom_to_lichess_elo(1950, "blitz", "lichess")
    assert native["mapped_elo"] == pytest.approx(1950.0)
    assert native["offset_applied"] == pytest.approx(0.0)
    assert native["is_out_of_distribution"] is False
    assert native["ood_badge"] is None
    assert native["confidence_tier"] == "native_in_distribution"

    # Missing rating stays NaN -> unknown band.
    miss = map_chesscom_to_lichess_elo(None, "blitz", "chesscom")
    assert np.isnan(miss["mapped_elo"])
    assert miss["elo_band"] == "unknown"
    assert miss["confidence_tier"] == "unavailable"


def test_user_calibration_hooks_and_refusal_of_unlabeled_data(bundle):
    # Paired user-supplied Elo calibration hook.
    rng = np.random.default_rng(7)
    cc_vals = np.linspace(800, 2400, 40)
    paired = pd.DataFrame(
        {
            "player_username": [f"u{i}" for i in range(40)],
            "chesscom_elo": cc_vals,
            "lichess_elo": cc_vals + 250.0 * (1.0 - (cc_vals - 800.0) / 2000.0) + rng.normal(0, 10, 40),
            "time_control_cat": ["blitz"] * 40,
        }
    )
    cal_fn, cal_metrics = fit_user_elo_mapping(paired, min_samples=10)
    assert cal_metrics["n_train"] > 0 and cal_metrics["n_val"] > 0
    assert np.isfinite(cal_metrics["isotonic_mae"]) and np.isfinite(cal_metrics["dummy_mae"])
    res = map_chesscom_to_lichess_elo(1500, "blitz", "chesscom", custom_calibrator=cal_fn)
    assert res["calibration_mode"] == "user_calibrated"
    assert res["confidence_tier"] == "user_calibrated"

    # Domain recalibrator strictly refuses missing or single-class labels.
    with pytest.raises(ValueError, match="never fabricates"):
        fit_user_domain_calibrator(pd.DataFrame({"player_username": ["a"]}), bundle)
    with pytest.raises(ValueError, match="No labels are fabricated"):
        fit_user_domain_calibrator(
            pd.DataFrame({"player_username": ["a", "b"], "is_bot": [0, 0]}),
            bundle,
            min_per_class=5,
        )


def test_sensitivity_helper_and_held_out_summary_populated(bundle, live_maia):
    assert len(HELD_OUT_SENSITIVITY_SUMMARY) == 5
    parsed = parse_pgn_text(SAMPLE_DEMOS["bot"]["pgn"])
    sens_df = evaluate_elo_offset_sensitivity(
        parsed["moves_df"],
        bundle=bundle,
        offsets=(0, 100, 200, 300),
        maia_scorer=live_maia,
        recompute_maia=False,
    )
    assert len(sens_df) == 5
    assert list(sens_df["scenario"]) == ["flat_0", "flat_100", "flat_200", "flat_300", "piecewise_mapped"]
    assert sens_df.loc[0, "band_change_rate"] == pytest.approx(0.0)
    assert sens_df.loc[0, "cpl_z_mean_abs_shift"] == pytest.approx(0.0)
    assert sens_df.loc[0, "inv_complexity_z_mean_abs_shift"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 4. Interactive Move Board State & Jargon-Free Tab 1 Verification
# ---------------------------------------------------------------------------


def test_move_click_board_state_selection(bundle, live_maia):
    res = analyze_pgn_text(
        SAMPLE_DEMOS["human2500"]["pgn"],
        bundle=bundle,
        maia_scorer=live_maia,
        target_username="tramador",
    )
    rep = build_plain_english_report(res, bundle)
    gid = rep["top_game_id"]
    moves = rep["game_moves_by_id"][gid]
    assert len(moves) >= 20

    # Default lands on a top critical move.
    default_state = select_board_move_state(moves, selected_ply=None, default_to_critical=True)
    assert default_state["is_top_move"] is True
    assert default_state["board_svg"].startswith("<svg")

    # Clicking ply 1 (1. Nf3) updates position, last-move highlight, and move note.
    first_mv = select_board_move_state(moves, selected_ply=1)
    assert first_mv["selected_ply"] == 1
    assert first_mv["move_label"] == f"1. {moves[0]['move_san']}"
    assert first_mv["prev_ply"] is None and first_mv["next_ply"] == 2
    assert first_mv["board_svg"] != default_state["board_svg"]
    assert first_mv["move_note"] != default_state["move_note"]
    assert not _TAB1_FORBIDDEN_RE.search(first_mv["move_note"])

    # Clicking Chess.com 1. e4 and 1... d5 moves updates position cleanly, and EVERY move yields SVG + data URI.
    cc_res = analyze_pgn_text(
        _CHESSCOM_CLK_ONLY_PGN,
        bundle=bundle,
        maia_scorer=live_maia,
        target_username="CcPlayerOne",
        allow_missing_eval=True,
        source="chesscom",
    )
    cc_rep = build_plain_english_report(cc_res, bundle)
    cc_moves = cc_rep["game_moves_by_id"]["chesscom_123456789"]
    st_e4 = select_board_move_state(cc_moves, selected_ply=1)
    st_d5 = select_board_move_state(cc_moves, selected_ply=2)
    assert st_e4["move_label"] == "1. e4"
    assert st_d5["move_label"] == "1... d5"
    assert st_e4["board_svg"] != st_d5["board_svg"]
    assert st_e4["board_svg_data_uri"].startswith("data:image/svg+xml;base64,")
    assert st_d5["board_svg_data_uri"].startswith("data:image/svg+xml;base64,")
    assert "no computer evaluation" in st_d5["move_note"].lower()
    for mv in cc_moves:
        mv_state = select_board_move_state(cc_moves, selected_ply=mv["ply"])
        assert mv_state["board_svg"].startswith("<svg")
        assert mv_state["board_svg_data_uri"].startswith("data:image/svg+xml;base64,")


def test_tab1_copy_is_jargon_free_for_all_demos(bundle, live_maia):
    for key, demo in SAMPLE_DEMOS.items():
        res = analyze_pgn_text(
            demo["pgn"],
            bundle=bundle,
            maia_scorer=live_maia,
            target_username=demo["target_username"],
        )
        rep = build_plain_english_report(res, bundle)
        tab1_texts = [rep["verdict"], rep["explanation"]]
        for sig in rep["signals"]:
            tab1_texts.extend(
                [sig["title"], sig["badge"], sig["player_metric_label"], sig["peer_metric_label"], sig["summary"]]
            )
        for mv in rep["top_moves"]:
            tab1_texts.extend(
                [mv["move_label"], mv["tag"], mv["eval_drop_label"], mv["think_time_label"], mv["maia_caption"], mv["move_note"]]
            )
        for text in tab1_texts:
            match = _TAB1_FORBIDDEN_RE.search(str(text))
            assert match is None, f"Forbidden jargon {match.group(0)!r} found on Tab 1 for demo {key!r}: {text!r}"


def test_streamlit_app_interactive_move_clicks_and_tab_separation():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception

    # Click built-in strong 2500+ human demo button.
    next(b for b in at.button if b.key == "demo_human2500").click().run(timeout=30)
    assert not at.exception
    assert not at.error

    # Verify clickable move buttons exist and clicking ply 1 updates session state.
    mv_btn_1 = next(
        b for b in at.button if (b.key or "").startswith("mv_btn_") and (b.key or "").endswith("_1")
    )
    mv_btn_1.click().run(timeout=30)
    assert not at.exception
    assert at.session_state["interactive_selected_ply"] == 1

    # Click a critical turning-point button and confirm board state updates.
    crit_btn = next(b for b in at.button if (b.key or "").startswith("crit_btn_"))
    expected_ply = int(crit_btn.key.split("_")[-1])
    crit_btn.click().run(timeout=30)
    assert not at.exception
    assert at.session_state["interactive_selected_ply"] == expected_ply

    # Confirm Tab 1 renders boards as base64 <img> (NEVER raw inline <svg> in st.html).
    tab1 = at.tabs[0]
    tab1_html_blocks = [str(h.value) for h in tab1.html]
    tab1_html_joined = "\n".join(tab1_html_blocks)
    assert "data:image/svg+xml;base64," in tab1_html_joined
    assert "<svg" not in tab1_html_joined.lower()

    # Strip tags from Tab 1 HTML (excluding <style>) and check all Tab 1 copy + sidebar are jargon-free.
    visible_html = " ".join(
        re.sub(r"<[^>]+>", " ", re.sub(r"<style.*?</style>", " ", blk, flags=re.S | re.I))
        for blk in tab1_html_blocks
    )
    sidebar_html = " ".join(
        re.sub(r"<[^>]+>", " ", str(h.value)) for h in at.sidebar.html
    )
    tab1_blob = " ".join(
        [str(m.value) for m in tab1.markdown]
        + [str(c.value) for c in tab1.caption]
        + [str(w.value) for w in tab1.warning]
        + [str(i.value) for i in tab1.info]
        + [visible_html, sidebar_html]
    )
    assert _TAB1_FORBIDDEN_RE.search(tab1_blob) is None, f"Jargon leaked into Tab 1: {_TAB1_FORBIDDEN_RE.search(tab1_blob).group(0)!r}"

    # Confirm Tab 2 holds the technical stats, Elo mapping, and sensitivity results.
    tab2 = at.tabs[1]
    tab2_blob = " ".join(
        [str(m.value) for m in tab2.markdown]
        + [str(c.value) for c in tab2.caption]
        + [str(s.value) for s in tab2.subheader]
    )
    assert "z-scores" in tab2_blob.lower()
    assert "entropy" in tab2_blob.lower()
    assert "log-odds" in tab2_blob.lower()
    assert "experimental / out-of-distribution" in tab2_blob.lower()
    assert "sensitivity" in tab2_blob.lower()


def test_streamlit_app_chesscom_1405_clock_only_ui():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception

    # Load a ~1405 Chess.com Rapid clock-only game directly into session state.
    at.session_state["active_pgn"] = _CHESSCOM_1405_RAPID_PGN
    at.session_state["active_target_user"] = "RapidPlayer1405"
    at.session_state["active_source_label"] = "Chess.com lookup: RapidPlayer1405 (1 game, rapid)"
    at.session_state["active_source"] = "chesscom"
    at.session_state["active_allow_missing_eval"] = True
    at.session_state["active_max_games"] = 5
    at.run(timeout=30)
    assert not at.exception
    assert not at.error

    tab1_html = "\n".join(str(h.value) for h in at.tabs[0].html)
    assert "~1405 Chess.com → ~1711 est. Lichess" in tab1_html
    assert "Clock-Only Pacing Score" in tab1_html
    assert "No Computer Eval" not in tab1_html
    assert "Needs Computer Eval" not in tab1_html
    assert "data:image/svg+xml;base64," in tab1_html
    assert "<svg" not in tab1_html.lower()
    assert "1500–2000 player" not in tab1_html
    assert "Opening Pace" in tab1_html
    assert "Middlegame Pace" in tab1_html
    assert "Endgame Pace" in tab1_html
    assert "Time-Trouble Habits" in tab1_html

    # Clicking a deepest-think jump button updates the interactive board cleanly.
    deep_btn = next(b for b in at.button if (b.key or "").startswith("deep_jump_"))
    expected_ply = int(deep_btn.key.split("_")[-2])
    deep_btn.click().run(timeout=30)
    assert not at.exception
    assert at.session_state["interactive_selected_ply"] == expected_ply


# ---------------------------------------------------------------------------
# 5. CLI --chesscom & Frozen Artifact Schema Invariance Tests
# ---------------------------------------------------------------------------


def test_cli_chesscom_mocked_and_frozen_bundle_schema(capsys):
    fake_payload = {
        "username": "CcPlayerOne",
        "source": "chesscom",
        "time_control_filter": "blitz",
        "archives_checked": 1,
        "games": [],
        "pgn_text": _CHESSCOM_CLK_ONLY_PGN,
        "n_games": 1,
        "n_games_with_clk": 1,
        "n_games_with_eval": 0,
    }
    with patch("src.cli.fetch_chesscom_games", return_value=fake_payload):
        rc = cli_main(["--chesscom", "CcPlayerOne", "--time-control", "blitz", "--technical", "--no-maia-download"])
    assert rc == 0
    out = capsys.readouterr().out
    assert OOD_BADGE_TEXT in out
    assert LIMITED_EVAL_BADGE_TEXT in out
    assert "Source / Elo mapping" in out

    # Confirm frozen models/v25_ipr_detector.joblib schema is 100% untouched.
    bundle = load_v25_bundle(DEFAULT_ARTIFACT_PATH)
    for k in REQUIRED_V25_ARTIFACT_KEYS:
        assert k in bundle
    assert bundle["artifact_version"] == "v2.5"
    assert list(bundle["feature_names"]) == list(V25_COMBINED_FEATURES)
    assert len(bundle["feature_names"]) == 30
