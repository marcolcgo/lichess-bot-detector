"""Unit & integration tests for v2.5 live inference, plain-English explainer,
board SVG rendering, PGN edge cases, Lichess API errors, CLI, and Streamlit app.
"""

from __future__ import annotations

import base64
from pathlib import Path
import sys
from unittest.mock import MagicMock

import pytest
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cli import main as cli_main  # noqa: E402
from src.v25_explainer import (  # noqa: E402
    ANTIQUE_BOARD_COLORS,
    build_plain_english_report,
    format_plain_english_cli,
    render_move_board_svg,
    svg_to_data_uri,
)
from src.v25_features import MaiaDivergenceScorer  # noqa: E402
from src.v25_inference import (  # noqa: E402
    DEFAULT_ARTIFACT_PATH,
    LichessAPIError,
    analyze_pgn_text,
    build_live_maia_scorer,
    ensure_maia_onnx_weights,
    fetch_lichess_games_pgn,
    load_v25_bundle,
    parse_pgn_text,
)
from src.v25_samples import SAMPLE_DEMOS  # noqa: E402

# Minimal valid game with BOTH %eval and %clk annotations (14 plies).
_VALID_PGN_BASE = """[Event "Rated Blitz game"]
[Site "https://lichess.org/TestVal1"]
[White "Alice"]
[Black "Bob"]
[Result "1/2-1/2"]
[WhiteElo "1750"]
[BlackElo "1740"]
[TimeControl "180+2"]

1. e4 { [%eval 0.25] [%clk 0:03:00] } e5 { [%eval 0.30] [%clk 0:03:00] }
2. Nf3 { [%eval 0.20] [%clk 0:02:58] } Nc6 { [%eval 0.25] [%clk 0:02:58] }
3. Bb5 { [%eval 0.30] [%clk 0:02:56] } a6 { [%eval 0.35] [%clk 0:02:55] }
4. Ba4 { [%eval 0.28] [%clk 0:02:54] } Nf6 { [%eval 0.30] [%clk 0:02:52] }
5. O-O { [%eval 0.25] [%clk 0:02:50] } Be7 { [%eval 0.32] [%clk 0:02:49] }
6. Re1 { [%eval 0.30] [%clk 0:02:47] } b5 { [%eval 0.38] [%clk 0:02:46] }
7. Bb3 { [%eval 0.35] [%clk 0:02:44] } d6 { [%eval 0.40] [%clk 0:02:42] } 1/2-1/2"""

# Same game with clocks only (%eval missing).
_MISSING_EVAL_PGN = """[Event "Rated Blitz game"]
[Site "https://lichess.org/NoEval1"]
[White "Alice"]
[Black "Bob"]
[Result "1/2-1/2"]
[WhiteElo "1750"]
[BlackElo "1740"]
[TimeControl "180+2"]

1. e4 { [%clk 0:03:00] } e5 { [%clk 0:03:00] }
2. Nf3 { [%clk 0:02:58] } Nc6 { [%clk 0:02:58] }
3. Bb5 { [%clk 0:02:56] } a6 { [%clk 0:02:55] }
4. Ba4 { [%clk 0:02:54] } Nf6 { [%clk 0:02:52] }
5. O-O { [%clk 0:02:50] } Be7 { [%clk 0:02:49] }
6. Re1 { [%clk 0:02:47] } b5 { [%clk 0:02:46] } 1/2-1/2"""

# Same game with evals only (%clk missing).
_MISSING_CLK_PGN = """[Event "Rated Blitz game"]
[Site "https://lichess.org/NoClk1"]
[White "Alice"]
[Black "Bob"]
[Result "1/2-1/2"]
[WhiteElo "1750"]
[BlackElo "1740"]
[TimeControl "180+2"]

1. e4 { [%eval 0.25] } e5 { [%eval 0.30] }
2. Nf3 { [%eval 0.20] } Nc6 { [%eval 0.25] }
3. Bb5 { [%eval 0.30] } a6 { [%eval 0.35] }
4. Ba4 { [%eval 0.28] } Nf6 { [%eval 0.30] }
5. O-O { [%eval 0.25] } Be7 { [%eval 0.32] }
6. Re1 { [%eval 0.30] } b5 { [%eval 0.38] } 1/2-1/2"""

# Short game (< 11 plies) with both tags.
_SHORT_PGN = """[Event "Rated Blitz game"]
[Site "https://lichess.org/Short1"]
[White "Alice"]
[Black "Bob"]
[Result "1-0"]
[WhiteElo "1750"]
[BlackElo "1740"]
[TimeControl "180+2"]

1. e4 { [%eval 0.25] [%clk 0:03:00] } e5 { [%eval 0.30] [%clk 0:03:00] }
2. Qh5 { [%eval -0.50] [%clk 0:02:58] } Nc6 { [%eval -0.40] [%clk 0:02:58] }
3. Bc4 { [%eval -0.30] [%clk 0:02:56] } Nf6 { [%eval 100.0] [%clk 0:02:55] }
4. Qxf7# { [%eval #1] [%clk 0:02:54] } 1-0"""


@pytest.fixture(scope="module")
def bundle():
    assert DEFAULT_ARTIFACT_PATH.exists(), "Frozen v2.5 model artifact must exist."
    return load_v25_bundle(DEFAULT_ARTIFACT_PATH)


@pytest.fixture(scope="module")
def live_maia():
    scorer, status = build_live_maia_scorer(auto_download=False)
    return scorer, status


# ---------------------------------------------------------------------------
# End-to-End Sample Inference & Plain-English Explainer Tests
# ---------------------------------------------------------------------------


def test_sample_demos_end_to_end_verdicts_and_dynamic_explanations(bundle, live_maia):
    scorer, _ = live_maia
    reports = {}

    for key, demo in SAMPLE_DEMOS.items():
        res = analyze_pgn_text(
            demo["pgn"],
            bundle=bundle,
            maia_scorer=scorer,
            target_username=demo["target_username"],
            max_games=10,
        )
        assert res["ok"] is True, f"Demo {key!r} failed: {res.get('error_message')}"
        rep = build_plain_english_report(res, bundle)
        assert rep["verdict"] == demo["expected_tier"], (
            f"Demo {key!r}: expected {demo['expected_tier']!r}, got {rep['verdict']!r}"
        )
        assert len(rep["signals"]) == 3
        assert [s["title"] for s in rep["signals"]] == [
            "Clock & Pacing Habits",
            "Accuracy vs. Rating Peers",
            "Human-Like vs. Engine-Like Choices",
        ]
        assert len(rep["top_moves"]) == 3
        for mv in rep["top_moves"]:
            assert mv["board_svg"].startswith("<svg")
            assert 'width="360"' in mv["board_svg"]
            assert mv["move_label"]
            assert mv["eval_drop_label"]
            assert mv["think_time_label"]
        reports[key] = rep

    # Explanations must be tailored to each player, never a generic static banner.
    assert reports["bot"]["explanation"] != reports["human2500"]["explanation"]
    assert reports["bot"]["explanation"] != reports["borderline"]["explanation"]
    assert reports["human2500"]["explanation"] != reports["borderline"]["explanation"]

    # Check domain-specific wording.
    assert "mechanical" in reports["bot"]["explanation"].lower()
    assert "no flag was raised" in reports["human2500"]["explanation"].lower()
    assert "3–10" in reports["borderline"]["explanation"]
    assert "mixed mix" not in format_plain_english_cli(reports["bot"]).lower()


def test_maia_offline_fallback_still_scores_cleanly(bundle, tmp_path):
    empty_dir = tmp_path / "empty_maia"
    empty_dir.mkdir()

    # auto_download=False simulates an offline environment with no local ONNX weights.
    offline_status = ensure_maia_onnx_weights(weights_dir=empty_dir, auto_download=False)
    assert offline_status["available"] is False
    assert offline_status["offline_fallback"] is True

    offline_scorer = MaiaDivergenceScorer(weights_dir=empty_dir, cache_path=None)
    demo = SAMPLE_DEMOS["human2500"]
    res = analyze_pgn_text(
        demo["pgn"],
        bundle=bundle,
        maia_scorer=offline_scorer,
        target_username=demo["target_username"],
    )
    assert res["ok"] is True
    rep = build_plain_english_report(res, bundle)
    assert rep["maia_available"] is False
    assert rep["signals"][2]["badge"] == "Unavailable offline"
    assert "unavailable offline" in rep["top_moves"][0]["maia_caption"].lower()


# ---------------------------------------------------------------------------
# SVG Board Rendering Tests
# ---------------------------------------------------------------------------


def test_render_move_board_svg_orientations_castling_and_promotion():
    # White normal move.
    svg_w = render_move_board_svg(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "e2e4",
        orientation_white=True,
        size=360,
    )
    assert svg_w.startswith("<svg")
    assert 'width="360"' in svg_w and 'height="360"' in svg_w
    assert "</svg>" in svg_w

    # Black orientation + castling move.
    svg_b = render_move_board_svg(
        "rnbqk2r/pppp1ppp/5n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
        "e8g8",
        orientation_white=False,
        size=360,
    )
    assert svg_b.startswith("<svg") and 'height="360"' in svg_b

    # Pawn promotion move.
    svg_promo = render_move_board_svg(
        "8/P7/8/8/8/8/8/4K2k w - - 0 1",
        "a7a8q",
        orientation_white=True,
        size=360,
    )
    assert svg_promo.startswith("<svg")

    # Illegal move raises cleanly instead of emitting a broken board.
    with pytest.raises(ValueError, match="Illegal move"):
        render_move_board_svg(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "e2e5",
        )

    # Antique wooden tournament palette & base64 data URI helper.
    for color_hex in (
        ANTIQUE_BOARD_COLORS["square light"],
        ANTIQUE_BOARD_COLORS["square dark"],
        ANTIQUE_BOARD_COLORS["margin"],
        ANTIQUE_BOARD_COLORS["square light lastmove"],
        ANTIQUE_BOARD_COLORS["coord"],
    ):
        assert color_hex in svg_w, f"Missing antique color {color_hex} in rendered SVG"

    uri = svg_to_data_uri(svg_w)
    assert uri.startswith("data:image/svg+xml;base64,")
    decoded = base64.b64decode(uri.split(",", 1)[1]).decode("utf-8")
    assert decoded.startswith("<svg") and "xmlns=" in decoded
    assert svg_to_data_uri("") == ""


# ---------------------------------------------------------------------------
# PGN Parsing Edge-Case Tests
# ---------------------------------------------------------------------------


def test_pgn_parsing_edge_cases():
    # Empty input.
    r_empty = parse_pgn_text("   \n\t  ")
    assert r_empty["ok"] is False
    assert r_empty["error_message"]

    # Missing %eval (clocks only).
    r_no_eval = parse_pgn_text(_MISSING_EVAL_PGN)
    assert r_no_eval["ok"] is False
    assert r_no_eval["audit"]["missing_eval_games"] == 1
    assert "%eval" in r_no_eval["error_message"]

    # Missing %clk (evals only).
    r_no_clk = parse_pgn_text(_MISSING_CLK_PGN)
    assert r_no_clk["ok"] is False
    assert r_no_clk["audit"]["missing_clk_games"] == 1
    assert "%clk" in r_no_clk["error_message"]

    # Short game (< 11 plies).
    r_short = parse_pgn_text(_SHORT_PGN)
    assert r_short["ok"] is False
    assert r_short["audit"]["too_short_games"] == 1

    # Mixed multi-game PGN: 1 valid + 1 missing %eval -> keeps valid game + emits warning.
    mixed = _VALID_PGN_BASE + "\n\n" + _MISSING_EVAL_PGN
    r_mixed = parse_pgn_text(mixed)
    assert r_mixed["ok"] is True
    assert r_mixed["audit"]["total_games"] == 2
    assert r_mixed["audit"]["valid_games"] == 1
    assert r_mixed["audit"]["missing_eval_games"] == 1
    assert any("%eval" in w for w in r_mixed["warnings"])


# ---------------------------------------------------------------------------
# Lichess API Politeness & Error Handling Tests
# ---------------------------------------------------------------------------


def test_fetch_lichess_games_error_handling():
    # Blank / malformed username rejected before making HTTP calls.
    with pytest.raises(LichessAPIError):
        fetch_lichess_games_pgn("   ")
    with pytest.raises(LichessAPIError):
        fetch_lichess_games_pgn("../bad user!")

    # HTTP 429 rate limit.
    sess_429 = MagicMock(spec=requests.Session)
    sess_429.get.return_value = MagicMock(status_code=429, text="")
    with pytest.raises(LichessAPIError) as exc_429:
        fetch_lichess_games_pgn("testuser", max_games=3, session=sess_429)
    assert exc_429.value.is_rate_limit is True
    assert "429" in exc_429.value.user_message
    # Verify polite User-Agent header was sent.
    _, kwargs = sess_429.get.call_args
    assert "User-Agent" in kwargs["headers"] and kwargs["headers"]["User-Agent"]

    # HTTP 404 not found.
    sess_404 = MagicMock(spec=requests.Session)
    sess_404.get.return_value = MagicMock(status_code=404, text="")
    with pytest.raises(LichessAPIError) as exc_404:
        fetch_lichess_games_pgn("nosuchuser123", session=sess_404)
    assert exc_404.value.status_code == 404

    # Network timeout.
    sess_to = MagicMock(spec=requests.Session)
    sess_to.get.side_effect = requests.Timeout("timed out")
    with pytest.raises(LichessAPIError) as exc_to:
        fetch_lichess_games_pgn("slowuser", session=sess_to)
    assert exc_to.value.is_timeout is True

    # Empty 200 response (no analyzed games with clocks).
    sess_empty = MagicMock(spec=requests.Session)
    sess_empty.get.return_value = MagicMock(status_code=200, text="   ")
    with pytest.raises(LichessAPIError) as exc_empty:
        fetch_lichess_games_pgn("noanalysisuser", session=sess_empty)
    assert "%eval" in exc_empty.value.user_message and "%clk" in exc_empty.value.user_message


# ---------------------------------------------------------------------------
# CLI & Streamlit App Smoke Tests
# ---------------------------------------------------------------------------


def test_cli_demo_and_pgn_file(tmp_path, capsys):
    rc_demo = cli_main(["--demo", "human2500", "--technical", "--no-maia-download"])
    assert rc_demo == 0
    out_demo = capsys.readouterr().out
    assert "VERDICT: CLEARED" in out_demo
    assert "Technical Stats" in out_demo

    pgn_file = tmp_path / "sample_bot.pgn"
    pgn_file.write_text(SAMPLE_DEMOS["bot"]["pgn"], encoding="utf-8")
    rc_pgn = cli_main(
        ["--pgn", str(pgn_file), "--player", "BattleBornThe1st", "--no-maia-download"]
    )
    assert rc_pgn == 0
    out_pgn = capsys.readouterr().out
    assert "VERDICT: FLAGGED" in out_pgn


def test_streamlit_app_smoke_test():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception

    # Click the built-in strong 2500+ human demo button and confirm zero exceptions.
    demo_btn = next(b for b in at.button if b.key == "demo_human2500")
    demo_btn.click().run(timeout=30)
    assert not at.exception
    assert not at.error
