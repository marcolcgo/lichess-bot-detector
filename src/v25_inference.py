"""Live v2.5 inference, polite Lichess API ingestion, PGN parsing, and on-demand Maia loading.

This module wraps the frozen ``models/v25_ipr_detector.joblib`` bundle without
modifying any training notebooks or feature-engineering modules.

Key design guarantees:
- Reuses ``expand_game_to_moves``, ``aggregate_v25_player_games``, and
  ``score_v25_player_games`` so live scoring matches training/evaluation exactly.
- Never imputes missing ``%eval`` or ``%clk`` tags; games missing either tag are
  flagged clearly to the user instead of silently filled with guesses.
- Uses an in-memory-only Maia cache (``cache_path=None``) so live web/CLI runs
  never write into ``data/processed/``.
- Gracefully downloads/converts CSSLab Maia ONNX weights on demand for cloud
  deployments, and falls back cleanly if offline or if ``onnxruntime`` fails.
"""

from __future__ import annotations

from collections.abc import Callable
import io
from pathlib import Path
import re
from typing import Any

import chess
import chess.pgn
import numpy as np
import pandas as pd
import requests

from src.data_loader import VALID_RESULTS
from src.elo_mapping import (
    LIMITED_EVAL_BADGE_TEXT,
    OOD_BADGE_TEXT,
    map_chesscom_to_lichess_elo,
)
from src.fetch_eval_games import (
    assign_elo_band,
    inspect_game_annotations,
    is_human_mimic_bot_username,
)
from src.preprocessing import expand_game_to_moves, parse_time_control
from src.v25_features import (
    MAIA_ELO_BAND_TO_MODEL,
    MaiaDivergenceScorer,
    aggregate_v25_player_games,
    annotate_inverse_complexity_flags,
    annotate_move_eval_signals,
    encode_fen_to_lc0_planes,
    load_v25_detector_artifact,
    score_v25_player_games,
    select_anomalous_moves,
    softmax_legal_policy,
)
from src.v25_rollup import aggregate_account_scores

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACT_PATH = REPO_ROOT / "models" / "v25_ipr_detector.joblib"
DEFAULT_MAIA_DIR = REPO_ROOT / "models" / "maia"

# Clear User-Agent per Lichess API guidelines (https://lichess.org/api).
LICHESS_USER_AGENT = "chess-ml-v25-detector/1.0 (https://github.com/marcocremades/chess-ml)"
MAIA_RELEASE_BASE_URL = "https://github.com/CSSLab/maia-chess/releases/download/v1.0"
REQUIRED_MAIA_MODELS: tuple[str, ...] = ("maia-1300", "maia-1500", "maia-1700", "maia-1900")

# Strict allowlist for Lichess usernames (letters, digits, underscores, hyphens).
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,30}$")


class LichessAPIError(Exception):
    """Structured error raised when fetching games from the Lichess API fails."""

    def __init__(
        self,
        user_message: str,
        status_code: int | None = None,
        is_rate_limit: bool = False,
        is_timeout: bool = False,
    ) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.status_code = status_code
        self.is_rate_limit = is_rate_limit
        self.is_timeout = is_timeout


def load_v25_bundle(artifact_path: Path | str = DEFAULT_ARTIFACT_PATH) -> dict[str, Any]:
    """Load and validate the frozen v2.5 joblib detector bundle."""
    return load_v25_detector_artifact(artifact_path)


def ensure_maia_onnx_weights(
    weights_dir: Path | str = DEFAULT_MAIA_DIR,
    models: tuple[str, ...] = REQUIRED_MAIA_MODELS,
    auto_download: bool = True,
    timeout_sec: float = 20.0,
) -> dict[str, Any]:
    """Ensure band-matched Maia ONNX weights exist locally, downloading if missing.

    On Streamlit Community Cloud, ``models/maia/`` is gitignored. This helper
    fetches CSSLab's official ``.pb.gz`` releases and converts them to ``.onnx``
    in pure NumPy + stdlib using ``scripts/convert_maia_pb_to_onnx.py``.
    """
    target_dir = Path(weights_dir)

    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return {
            "available": False,
            "offline_fallback": True,
            "found_weights": [],
            "downloaded": [],
            "message": (
                "Maia human-move comparison is unavailable (onnxruntime not installed). "
                "Scoring continues with Clock & Pacing and Accuracy vs. Rating Peers."
            ),
        }

    target_dir.mkdir(parents=True, exist_ok=True)
    found: list[str] = []
    downloaded: list[str] = []
    missing_errors: list[str] = []

    for model_name in models:
        onnx_path = target_dir / f"{model_name}.onnx"
        if onnx_path.exists() and onnx_path.stat().st_size > 0:
            found.append(model_name)
            continue

        if not auto_download:
            continue

        pb_path = target_dir / f"{model_name}.pb.gz"
        url = f"{MAIA_RELEASE_BASE_URL}/{model_name}.pb.gz"
        try:
            # Reuse cached .pb.gz if already present; otherwise download from GitHub Releases.
            if not (pb_path.exists() and pb_path.stat().st_size > 0):
                resp = requests.get(
                    url,
                    headers={"User-Agent": LICHESS_USER_AGENT},
                    timeout=timeout_sec,
                )
                if resp.status_code != 200:
                    missing_errors.append(f"{model_name} (HTTP {resp.status_code})")
                    continue
                pb_path.write_bytes(resp.content)

            from scripts.convert_maia_pb_to_onnx import convert_maia_pb_to_onnx

            convert_maia_pb_to_onnx(pb_path, onnx_path)
            if onnx_path.exists() and onnx_path.stat().st_size > 0:
                found.append(model_name)
                downloaded.append(model_name)
        except (requests.RequestException, OSError, ValueError, RuntimeError) as exc:
            missing_errors.append(f"{model_name} ({type(exc).__name__})")

    if not found:
        return {
            "available": False,
            "offline_fallback": True,
            "found_weights": [],
            "downloaded": [],
            "message": (
                "Maia human-move comparison is currently unavailable (offline or unable to "
                "download weights). Scoring continues with Clock & Pacing and Accuracy vs. Rating Peers."
            ),
        }

    msg = f"Maia ready with {len(found)} model(s): {', '.join(sorted(found))}."
    if downloaded:
        msg += f" (Downloaded on demand: {', '.join(downloaded)}.)"
    if missing_errors:
        msg += f" Missing: {', '.join(missing_errors)}."

    return {
        "available": True,
        "offline_fallback": False,
        "found_weights": sorted(found),
        "downloaded": downloaded,
        "message": msg,
    }


def build_live_maia_scorer(
    weights_dir: Path | str = DEFAULT_MAIA_DIR,
    auto_download: bool = True,
    timeout_sec: float = 20.0,
) -> tuple[MaiaDivergenceScorer, dict[str, Any]]:
    """Build a live in-memory Maia scorer (never writes to ``data/processed/``)."""
    maia_status = ensure_maia_onnx_weights(
        weights_dir=weights_dir,
        auto_download=auto_download,
        timeout_sec=timeout_sec,
    )
    # cache_path=None keeps live web/CLI inference stateless on local disk.
    scorer = MaiaDivergenceScorer(weights_dir=weights_dir, cache_path=None)
    return scorer, maia_status


def fetch_lichess_games_pgn(
    username: str,
    max_games: int = 5,
    timeout_sec: float = 20.0,
    session: requests.Session | None = None,
) -> str:
    """Fetch up to N (1–10) recent rated games with ``%eval`` and ``%clk`` tags from Lichess."""
    clean_user = (username or "").strip()
    if not clean_user:
        raise LichessAPIError("Please enter a Lichess username before running an analysis.")
    if not _USERNAME_RE.match(clean_user):
        raise LichessAPIError(
            f"'{clean_user}' doesn't look like a valid Lichess username "
            "(use letters, numbers, underscores, or hyphens only)."
        )

    n_games = max(1, min(10, int(max_games)))
    sess = session or requests.Session()
    url = f"https://lichess.org/api/games/user/{clean_user}"
    headers = {
        "Accept": "application/x-chess-pgn",
        "User-Agent": LICHESS_USER_AGENT,
    }
    params = {
        "max": n_games,
        "rated": "true",
        "analysed": "true",
        "evals": "true",
        "clocks": "true",
        "pgnInJson": "false",
        "perfType": "bullet,blitz,rapid,classical",
    }

    try:
        resp = sess.get(url, params=params, headers=headers, timeout=timeout_sec)
    except requests.Timeout as exc:
        raise LichessAPIError(
            "Lichess took too long to respond (timeout). Please try again in a moment "
            "or paste a PGN directly.",
            is_timeout=True,
        ) from exc
    except requests.RequestException as exc:
        raise LichessAPIError(
            "Could not reach Lichess (network error). Check your connection or try a "
            "built-in demo / pasted PGN."
        ) from exc

    if resp.status_code == 404:
        raise LichessAPIError(
            f"Lichess account '{clean_user}' was not found. Double-check the spelling.",
            status_code=404,
        )
    if resp.status_code == 429:
        raise LichessAPIError(
            "Lichess rate limit reached (HTTP 429). Please wait about 60 seconds before "
            "trying again, or upload/paste a PGN directly.",
            status_code=429,
            is_rate_limit=True,
        )
    if resp.status_code != 200:
        raise LichessAPIError(
            f"Lichess returned an unexpected error (HTTP {resp.status_code}). "
            "Please try again later or paste a PGN directly.",
            status_code=resp.status_code,
        )

    pgn_text = (resp.text or "").strip()
    if not pgn_text:
        raise LichessAPIError(
            f"No recent rated games with computer analysis (%eval) and clocks (%clk) were "
            f"found for '{clean_user}'. Full 3-signal scoring requires Lichess "
            "computer-analyzed games with clocks.",
            status_code=200,
        )
    return pgn_text


def _extract_san_and_fens(game: chess.pgn.Game) -> list[dict[str, str]]:
    """Walk one parsed PGN game and record SAN and FEN snapshots per ply."""
    board = game.board()
    out: list[dict[str, str]] = []
    node = game.next()
    while node is not None and node.move is not None:
        fen_before = board.fen()
        san = board.san(node.move)
        board.push(node.move)
        out.append({"move_san": san, "fen_before": fen_before, "fen_after": board.fen()})
        node = node.next()
    return out


def _detect_game_source(headers: chess.pgn.Headers, explicit_source: str = "auto") -> str:
    """Detect whether a PGN game originates from Chess.com, Lichess, or a generic PGN."""
    src = str(explicit_source or "auto").strip().lower()
    if src in {"chesscom", "chess.com", "chess_com"}:
        return "chesscom"
    if src in {"lichess", "lichess.org"}:
        return "lichess"
    if src == "pgn":
        return "pgn"
    site_low = str(headers.get("Site") or "").lower()
    link_low = str(headers.get("Link") or "").lower()
    if "chess.com" in site_low or "chess.com" in link_low:
        return "chesscom"
    if "lichess.org" in site_low:
        return "lichess"
    return "pgn"


def parse_pgn_text(
    pgn_text: str,
    min_post_open_plies: int = 11,
    allow_missing_eval: bool = False,
    source: str = "auto",
    custom_elo_calibrator: Callable[[float, str], float] | None = None,
) -> dict[str, Any]:
    """Parse single- or multi-game PGN text into v2.5 move rows with strict annotation checks.

    Never imputes or fabricates missing ``%eval`` or ``%clk`` tags. When
    ``allow_missing_eval=True`` (used for Chess.com live lookups without Stockfish),
    games with ``%clk`` but no ``%eval`` are kept with ``eval_cp = NaN`` and clearly
    marked as limited clock-only games.
    """
    audit = {
        "total_games": 0,
        "valid_games": 0,
        "missing_eval_games": 0,
        "limited_eval_games": 0,
        "missing_clk_games": 0,
        "too_short_games": 0,
        "parse_error_games": 0,
    }
    warnings: list[str] = []
    games_meta: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    detected_sources: set[str] = set()

    raw = (pgn_text or "").strip()
    if not raw:
        return {
            "ok": False,
            "moves_df": pd.DataFrame(),
            "games_meta": [],
            "audit": audit,
            "warnings": [],
            "source_detected": "pgn",
            "has_eval_coverage": "missing",
            "error_message": "No PGN text provided. Paste a PGN, upload a .pgn file, or pick a built-in example.",
        }

    text_io = io.StringIO(raw)
    idx = 0
    while True:
        try:
            game = chess.pgn.read_game(text_io)
        except Exception:
            audit["parse_error_games"] += 1
            break
        if game is None:
            break

        idx += 1
        audit["total_games"] += 1
        headers = game.headers
        white_user = (headers.get("White") or "White").strip() or "White"
        black_user = (headers.get("Black") or "Black").strip() or "Black"
        orig_result = (headers.get("Result") or "*").strip()
        site_raw = (headers.get("Site") or "").strip()
        link_raw = (headers.get("Link") or "").strip()
        site_url = site_raw if site_raw.startswith("http") else (link_raw if link_raw.startswith("http") else "")
        tc_raw = (headers.get("TimeControl") or "?").strip()
        date_str = (headers.get("Date") or "").strip()
        game_source = _detect_game_source(headers, explicit_source=source)

        n_moves, clk_moves, eval_moves, _ = inspect_game_annotations(game)
        has_eval = eval_moves > 0
        has_clk = clk_moves > 0

        if game.errors:
            audit["parse_error_games"] += 1
            continue
        if not has_eval:
            audit["missing_eval_games"] += 1
        if not has_clk:
            audit["missing_clk_games"] += 1

        if not has_clk:
            continue
        if not has_eval and not allow_missing_eval:
            continue
        if n_moves < min_post_open_plies:
            audit["too_short_games"] += 1
            continue

        # Normalize missing/unfinished Result header only for parsing (Result is never a feature).
        if orig_result not in VALID_RESULTS:
            game.headers["Result"] = "1/2-1/2"

        move_rows = expand_game_to_moves(
            game,
            idx=idx,
            min_moves=6,
            include_eval=True,
            include_move_uci=True,
        )
        if not move_rows:
            audit["parse_error_games"] += 1
            continue

        san_fens = _extract_san_and_fens(game)
        if len(san_fens) != len(move_rows):
            audit["parse_error_games"] += 1
            continue

        # Map ratings per side once per game (identity for Lichess/PGN; piecewise for Chess.com).
        white_elo_raw = move_rows[0]["player_elo"] if int(move_rows[0]["is_white"]) == 1 else move_rows[0]["opponent_elo"]
        black_elo_raw = move_rows[0]["opponent_elo"] if int(move_rows[0]["is_white"]) == 1 else move_rows[0]["player_elo"]
        tc_cat = str(move_rows[0].get("time_control_cat") or "other")
        white_map = map_chesscom_to_lichess_elo(
            white_elo_raw,
            time_control=tc_cat,
            source=game_source,
            custom_calibrator=custom_elo_calibrator,
        )
        black_map = map_chesscom_to_lichess_elo(
            black_elo_raw,
            time_control=tc_cat,
            source=game_source,
            custom_calibrator=custom_elo_calibrator,
        )

        # Restore original header value for display metadata.
        game_id = move_rows[0]["game_id"]
        for row, sf in zip(move_rows, san_fens):
            is_w = int(row["is_white"]) == 1
            side_map = white_map if is_w else black_map
            row["player_username"] = white_user if is_w else black_user
            row["opponent_username"] = black_user if is_w else white_user
            row["raw_player_elo"] = side_map["raw_elo"]
            row["mapped_player_elo"] = side_map["mapped_elo"]
            row["raw_elo_band"] = side_map["raw_elo_band"]
            # Use the Lichess-equivalent band for Elo-normalized peer lookups while
            # keeping the original rating available for transparency.
            row["elo_band"] = side_map["elo_band"]
            row["elo_offset_applied"] = side_map["offset_applied"]
            row["elo_confidence_tier"] = side_map["confidence_tier"]
            row["near_band_boundary"] = side_map["near_band_boundary"]
            row["is_ood_source"] = side_map["is_out_of_distribution"]
            row["ood_badge"] = side_map["ood_badge"]
            row["elo_calibration_mode"] = side_map["calibration_mode"]
            row["elo_tc_category"] = side_map["time_control_category"]
            row["game_source"] = game_source
            row["game_has_eval"] = has_eval
            row["source"] = "live_input"
            row["is_human_mimic_bot"] = bool(
                row["is_bot"] == 1 and is_human_mimic_bot_username(row["player_username"])
            )
            row["move_san"] = sf["move_san"]
            row["fen_before"] = sf["fen_before"]
            row["fen_after"] = sf["fen_after"]
            row["site_url"] = site_url
            row["time_control_raw"] = tc_raw
            row["date_str"] = date_str

        all_rows.extend(move_rows)
        audit["valid_games"] += 1
        if not has_eval:
            audit["limited_eval_games"] += 1
        detected_sources.add(game_source)
        games_meta.append(
            {
                "game_id": game_id,
                "white": white_user,
                "black": black_user,
                "result": orig_result,
                "site_url": site_url,
                "time_control": tc_raw,
                "time_control_cat": tc_cat,
                "date": date_str,
                "n_moves": n_moves,
                "eval_moves": eval_moves,
                "clk_moves": clk_moves,
                "has_eval": has_eval,
                "source": game_source,
            }
        )

    # Determine overall %eval coverage for valid kept games.
    if audit["valid_games"] == 0 or audit["limited_eval_games"] == audit["valid_games"]:
        eval_coverage = "missing"
    elif audit["limited_eval_games"] > 0:
        eval_coverage = "partial"
    else:
        eval_coverage = "full"

    source_detected = (
        "chesscom"
        if "chesscom" in detected_sources
        else ("lichess" if "lichess" in detected_sources else "pgn")
    )

    # Build plain-English warnings whenever any game was skipped or lacks computer evals.
    if audit["limited_eval_games"] > 0:
        warnings.append(
            f"{audit['limited_eval_games']} of {audit['valid_games']} game(s) do not include "
            "computer move evaluations, so accuracy and human-move comparisons were skipped "
            "for those games and only clock habits were checked (Experimental / Limited mode)."
        )
    if not allow_missing_eval and (audit["missing_eval_games"] > 0 or audit["missing_clk_games"] > 0):
        parts = []
        if audit["missing_eval_games"] > 0:
            parts.append(f"{audit['missing_eval_games']} missing %eval computer evaluations")
        if audit["missing_clk_games"] > 0:
            parts.append(f"{audit['missing_clk_games']} missing %clk clock timestamps")
        warnings.append(
            f"Skipped game(s): {', '.join(parts)}. Full 3-signal scoring requires "
            "computer-analyzed games with both %eval and %clk tags "
            "(on Lichess, click 'Request a computer analysis', then export PGN with clocks & evals)."
        )
    elif allow_missing_eval and audit["missing_clk_games"] > 0:
        warnings.append(
            f"Skipped {audit['missing_clk_games']} game(s) missing clock timestamps (%clk)."
        )
    if audit["too_short_games"] > 0:
        warnings.append(
            f"Skipped {audit['too_short_games']} very short game(s) with fewer than "
            f"{min_post_open_plies} half-moves (analysis starts after the opening, move 6)."
        )
    if audit["parse_error_games"] > 0:
        warnings.append(
            f"Skipped {audit['parse_error_games']} game(s) that could not be parsed cleanly."
        )

    if audit["valid_games"] == 0:
        if audit["total_games"] == 0:
            err = (
                "No valid PGN game was detected. Check that your input starts with standard PGN "
                "headers/moves and includes clock timestamps (and computer evaluations for full 3-signal checks)."
            )
        elif allow_missing_eval:
            err = (
                "None of the provided games had clock timestamps with enough post-opening moves "
                "(analysis starts after move 6)."
            )
        else:
            err = (
                "None of the provided games had both computer evaluations (%eval) and clock "
                "timestamps (%clk) with enough post-opening moves. Full 3-signal scoring requires "
                "computer-analyzed games with clocks — on Lichess, run 'Request a computer analysis' "
                "and export the PGN with clocks & evals enabled."
            )
        return {
            "ok": False,
            "moves_df": pd.DataFrame(),
            "games_meta": games_meta,
            "audit": audit,
            "warnings": warnings,
            "source_detected": source_detected,
            "has_eval_coverage": eval_coverage,
            "error_message": err,
        }

    return {
        "ok": True,
        "moves_df": pd.DataFrame(all_rows),
        "games_meta": games_meta,
        "audit": audit,
        "warnings": warnings,
        "source_detected": source_detected,
        "has_eval_coverage": eval_coverage,
        "error_message": None,
    }


def _maia_move_detail(
    maia_scorer: MaiaDivergenceScorer,
    fen_before: str,
    move_uci: str,
    elo_band: str,
) -> tuple[float, str | None, float]:
    """Return ``(played_prob, top_human_san, top_human_prob)`` for one position."""
    model_name = MAIA_ELO_BAND_TO_MODEL.get(str(elo_band), MAIA_ELO_BAND_TO_MODEL["unknown"])
    played_prob = float("nan")
    top_san: str | None = None
    top_prob = float("nan")

    try:
        played_prob = float(maia_scorer.score_move(fen_before, move_uci, elo_band))
    except Exception:
        return float("nan"), None, float("nan")

    # Best human move lookup (uses cached ONNX session when live Maia is loaded).
    if maia_scorer.policy_fn is None:
        try:
            sess = maia_scorer._get_session(model_name)
            if sess is not None:
                board = chess.Board(fen_before)
                planes = encode_fen_to_lc0_planes(board)
                logits = sess.run(None, {sess.get_inputs()[0].name: planes})[0][0]
                dist = softmax_legal_policy(logits, board)
                if dist:
                    best_uci, best_p = max(dist.items(), key=lambda kv: kv[1])
                    top_san = board.san(chess.Move.from_uci(best_uci))
                    top_prob = float(best_p)
        except Exception:
            pass
    else:
        try:
            dist = maia_scorer.policy_fn(fen_before, elo_band)
            if isinstance(dist, dict) and dist:
                board = chess.Board(fen_before)
                best_uci, best_p = max(dist.items(), key=lambda kv: kv[1])
                if chess.Move.from_uci(best_uci) in board.legal_moves:
                    top_san = board.san(chess.Move.from_uci(best_uci))
                    top_prob = float(best_p)
        except Exception:
            pass

    return played_prob, top_san, top_prob


def _format_time_control_label(tc_raw: str, tc_cat: str) -> str:
    """Format raw PGN TimeControl (e.g., '600' or '180+2') as '10+0 Rapid' or '3+2 Blitz'."""
    base_sec, inc_sec, parsed_cat = parse_time_control(tc_raw)
    cat = parsed_cat if parsed_cat != "other" else (tc_cat if tc_cat and tc_cat != "other" else "")
    cat_label = cat.title() if cat else ""
    if np.isfinite(base_sec) and np.isfinite(inc_sec):
        base_str = f"{int(base_sec // 60)}" if base_sec % 60 == 0 else f"{base_sec / 60.0:.1f}"
        inc_str = f"{int(inc_sec)}" if inc_sec == int(inc_sec) else f"{inc_sec:.1f}"
        return f"{base_str}+{inc_str} {cat_label}".strip()
    if tc_raw and tc_raw not in {"?", "-"}:
        return f"{tc_raw} {cat_label}".strip()
    return cat_label or "Unknown"


def _player_result_label(result: str, color: str) -> str:
    """Translate PGN result header into Win / Loss / Draw for the inspected player."""
    res = str(result or "").strip()
    if res == "1/2-1/2":
        return "Draw"
    if res == "1-0":
        return "Win" if color == "white" else "Loss"
    if res == "0-1":
        return "Win" if color == "black" else "Loss"
    return "Other"


def _ply_phase_label(ply: int) -> str:
    """Match chess-player-friendly game phase buckets used in the clock report."""
    if ply <= 16:
        return "Opening"
    if ply <= 60:
        return "Middlegame"
    return "Endgame"


def _compute_positional_maia_insights(
    moves_df: pd.DataFrame,
    per_game_rows: list[dict[str, Any]],
    maia_scorer: MaiaDivergenceScorer,
    max_total_positions: int = 40,
) -> dict[str, Any]:
    """Run band-matched Maia directly on non-opening positions when ``%eval`` is absent.

    ML rigor note:
    - This NEVER modifies ``user_pg`` features passed to the frozen v2.5 model and
      NEVER fabricates ``%eval`` tags. It only powers descriptive human-move match
      stats and interactive board notes for clock-only (e.g., Chess.com API) lookups.
    - Caps scored positions across all games at ``max_total_positions`` so CPU/Cloud
      inference stays fast (~<0.5s with batched ONNX forward passes).
    """
    empty_out: dict[str, Any] = {
        "available": False,
        "model_name": None,
        "n_scored": 0,
        "mean_prob": float("nan"),
        "top1_match_rate": float("nan"),
        "top3_match_rate": float("nan"),
        "surprising_count": 0,
        "surprising_rate": float("nan"),
        "per_game": {},
        "most_natural_moves": [],
        "most_surprising_moves": [],
        "by_game_ply": {},
    }
    if not per_game_rows or moves_df.empty:
        return empty_out
    if not maia_scorer.backend_status().get("available", False):
        return empty_out

    n_games = len(per_game_rows)
    per_game_budget = max(4, int(np.ceil(max_total_positions / max(1, n_games))))
    selected_candidates: list[dict[str, Any]] = []

    for g_info in per_game_rows:
        gid = str(g_info["game_id"])
        g_color = str(g_info["color"])
        g_is_white = 1 if g_color == "white" else 0
        g_band = str(g_info["elo_band"])
        g_opp = str(g_info.get("opponent", ""))
        g_mv = moves_df[(moves_df["game_id"] == gid) & (moves_df["is_white"] == g_is_white)].copy()
        if g_mv.empty:
            continue
        g_mv = g_mv[
            g_mv["fen_before"].astype(str).str.len().gt(0)
            & g_mv["move_uci"].astype(str).str.len().gt(0)
        ].sort_values("ply")
        if g_mv.empty:
            continue

        # 1) Prioritize the player's longest-think post-opening decisions (up to 3 per game).
        think_pool = g_mv[(g_mv["ply"] > 10) & g_mv["think_time_sec"].notna()]
        if think_pool.empty:
            think_pool = g_mv[(g_mv["ply"] > 6) & g_mv["think_time_sec"].notna()]
        deep_plies = (
            think_pool.sort_values("think_time_sec", ascending=False)["ply"].head(3).astype(int).tolist()
        )

        # 2) Add evenly spaced middlegame/endgame positions (ply >= 16; fallback ply > 10 for short games).
        pos_pool = g_mv[g_mv["ply"] >= 16]
        if len(pos_pool) < 3:
            pos_pool = g_mv[g_mv["ply"] > 10]
        if pos_pool.empty:
            pos_pool = g_mv

        chosen_plies: list[int] = list(dict.fromkeys(deep_plies))
        remaining_slots = max(0, per_game_budget - len(chosen_plies))
        extra_pool = pos_pool[~pos_pool["ply"].isin(chosen_plies)]
        if remaining_slots > 0 and not extra_pool.empty:
            if len(extra_pool) <= remaining_slots:
                sample_idx = np.arange(len(extra_pool))
            else:
                sample_idx = np.linspace(0, len(extra_pool) - 1, remaining_slots, dtype=int)
            for p_val in extra_pool.iloc[sample_idx]["ply"].astype(int).tolist():
                if p_val not in chosen_plies:
                    chosen_plies.append(p_val)

        sub = g_mv[g_mv["ply"].isin(chosen_plies)].sort_values("ply")
        for _, r in sub.iterrows():
            ply = int(r["ply"])
            move_no = (ply + 1) // 2
            is_w = int(r["is_white"]) == 1
            tt = float(r["think_time_sec"]) if np.isfinite(r.get("think_time_sec", np.nan)) else float("nan")
            clk = float(r["clk_sec"]) if np.isfinite(r.get("clk_sec", np.nan)) else float("nan")
            selected_candidates.append(
                {
                    "game_id": gid,
                    "color": g_color,
                    "opponent": g_opp,
                    "elo_band": g_band,
                    "model_name": MAIA_ELO_BAND_TO_MODEL.get(g_band, MAIA_ELO_BAND_TO_MODEL["unknown"]),
                    "ply": ply,
                    "move_no": move_no,
                    "side_dot": "." if is_w else "...",
                    "is_white": is_w,
                    "move_san": str(r.get("move_san") or r.get("move_uci") or ""),
                    "move_uci": str(r.get("move_uci") or ""),
                    "fen_before": str(r.get("fen_before") or ""),
                    "fen_after": str(r.get("fen_after") or ""),
                    "think_time_sec": tt,
                    "clk_sec": clk,
                    "phase": _ply_phase_label(ply),
                    "is_deep_think": ply in deep_plies,
                }
            )

    if not selected_candidates:
        return empty_out

    # Keep global cap while preserving deep-think moves first across games.
    if len(selected_candidates) > max_total_positions:
        deep_first = [c for c in selected_candidates if c["is_deep_think"]]
        others = [c for c in selected_candidates if not c["is_deep_think"]]
        selected_candidates = (deep_first + others)[:max_total_positions]

    # Batch-evaluate legal policy distributions once per unique (model_name, fen_before).
    policy_lookup: dict[tuple[str, str], dict[str, float]] = {}
    if maia_scorer.policy_fn is not None:
        seen_keys: set[tuple[str, str]] = set()
        for item in selected_candidates:
            pk = (item["model_name"], item["fen_before"])
            if pk in seen_keys:
                continue
            seen_keys.add(pk)
            try:
                dist = maia_scorer.policy_fn(item["fen_before"], item["elo_band"])
                if isinstance(dist, dict) and dist:
                    policy_lookup[pk] = {str(k): float(v) for k, v in dist.items() if np.isfinite(float(v))}
            except Exception:
                continue
    else:
        by_model: dict[str, list[str]] = {}
        seen_fens: dict[str, set[str]] = {}
        for item in selected_candidates:
            m_name = item["model_name"]
            fen = item["fen_before"]
            bucket = seen_fens.setdefault(m_name, set())
            if fen not in bucket:
                bucket.add(fen)
                by_model.setdefault(m_name, []).append(fen)

        for m_name, fens in by_model.items():
            try:
                sess = maia_scorer._get_session(m_name)
                if sess is None:
                    continue
                input_name = sess.get_inputs()[0].name
                for start in range(0, len(fens), 64):
                    chunk = fens[start : start + 64]
                    boards = [chess.Board(f) for f in chunk]
                    batch_planes = np.concatenate([encode_fen_to_lc0_planes(b) for b in boards], axis=0)
                    logits_batch = sess.run(None, {input_name: batch_planes})[0]
                    for fen, logits in zip(chunk, logits_batch):
                        board = chess.Board(fen)
                        dist = softmax_legal_policy(logits, board)
                        if dist:
                            policy_lookup[(m_name, fen)] = dist
            except Exception:
                continue

    scored_items: list[dict[str, Any]] = []
    by_game_ply: dict[tuple[str, int], dict[str, Any]] = {}
    for item in selected_candidates:
        dist = policy_lookup.get((item["model_name"], item["fen_before"]))
        if not dist:
            continue
        uci = item["move_uci"]
        if uci not in dist:
            continue

        ranked = sorted(dist.items(), key=lambda kv: kv[1], reverse=True)
        rank_idx = next((idx + 1 for idx, (mv_u, _) in enumerate(ranked) if mv_u == uci), len(ranked))
        played_prob = float(np.clip(dist[uci], 0.0, 1.0))
        top_uci, top_prob = ranked[0]
        top_san: str | None = None
        try:
            board = chess.Board(item["fen_before"])
            mv_obj = chess.Move.from_uci(top_uci)
            if mv_obj in board.legal_moves:
                top_san = board.san(mv_obj)
        except Exception:
            top_san = top_uci

        is_top1 = rank_idx == 1
        is_top3 = rank_idx <= 3
        is_surprising = played_prob < 0.08
        enriched = {
            **item,
            "move_label": f"{item['move_no']}{item['side_dot']} {item['move_san']}",
            "maia_prob": played_prob,
            "maia_top_uci": top_uci,
            "maia_top_san": top_san,
            "maia_top_prob": float(np.clip(top_prob, 0.0, 1.0)),
            "maia_rank": int(rank_idx),
            "is_maia_top1": is_top1,
            "is_maia_top3": is_top3,
            "is_surprising": is_surprising,
        }
        scored_items.append(enriched)
        by_game_ply[(item["game_id"], item["ply"])] = {
            "maia_prob": played_prob,
            "maia_top_san": top_san,
            "maia_top_prob": float(np.clip(top_prob, 0.0, 1.0)),
            "maia_rank": int(rank_idx),
            "is_maia_top1": is_top1,
            "is_maia_top3": is_top3,
            "is_positional_maia": True,
        }

    if not scored_items:
        return empty_out

    probs = np.array([s["maia_prob"] for s in scored_items], dtype=float)
    top1_hits = np.array([1.0 if s["is_maia_top1"] else 0.0 for s in scored_items], dtype=float)
    top3_hits = np.array([1.0 if s["is_maia_top3"] else 0.0 for s in scored_items], dtype=float)
    surp_hits = np.array([1.0 if s["is_surprising"] else 0.0 for s in scored_items], dtype=float)

    per_game_stats: dict[str, dict[str, Any]] = {}
    for s in scored_items:
        per_game_stats.setdefault(s["game_id"], []).append(s)
    per_game_summary = {
        gid: {
            "n_scored": len(items),
            "mean_prob": float(np.mean([x["maia_prob"] for x in items])),
            "top1_rate": float(np.mean([1.0 if x["is_maia_top1"] else 0.0 for x in items])),
            "top3_rate": float(np.mean([1.0 if x["is_maia_top3"] else 0.0 for x in items])),
        }
        for gid, items in per_game_stats.items()
    }

    sorted_by_prob = sorted(scored_items, key=lambda x: x["maia_prob"], reverse=True)
    most_natural = [{**x, "category": "most_natural"} for x in sorted_by_prob[:3]]
    natural_keys = {(x["game_id"], x["ply"]) for x in most_natural}
    # Pick distinct moves for "most surprising" when enough positions were scored.
    surprising_pool = [x for x in reversed(sorted_by_prob) if (x["game_id"], x["ply"]) not in natural_keys]
    if not surprising_pool:
        surprising_pool = list(reversed(sorted_by_prob))
    most_surprising = [{**x, "category": "most_surprising"} for x in surprising_pool[:3]]

    model_modes = pd.Series([s["model_name"] for s in scored_items]).mode()
    primary_model = str(model_modes.iloc[0]) if not model_modes.empty else "maia-1700"

    return {
        "available": True,
        "model_name": primary_model,
        "n_scored": int(len(scored_items)),
        "mean_prob": float(np.mean(probs)),
        "top1_match_rate": float(np.mean(top1_hits)),
        "top3_match_rate": float(np.mean(top3_hits)),
        "surprising_count": int(surp_hits.sum()),
        "surprising_rate": float(np.mean(surp_hits)),
        "per_game": per_game_summary,
        "most_natural_moves": most_natural,
        "most_surprising_moves": most_surprising,
        "by_game_ply": by_game_ply,
    }


def _compute_clock_insights(
    moves_df: pd.DataFrame,
    per_game_rows: list[dict[str, Any]],
    pos_maia_by_gp: dict[tuple[str, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build deep chess-player pacing insights (phases, time trouble, rhythm, deep thinks)."""
    pos_lookup = pos_maia_by_gp or {}
    empty_phase = {"mean_sec": float("nan"), "median_sec": float("nan"), "n_moves": 0}
    if not per_game_rows or moves_df.empty:
        return {
            "dominant_tc_cat": "unknown",
            "tc_labels": [],
            "is_mixed_tc": False,
            "phases": {"opening": empty_phase, "middlegame": empty_phase, "endgame": empty_phase},
            "time_trouble": {
                "n_low_time_moves": 0,
                "pct_low_time_moves": 0.0,
                "games_with_time_trouble": 0,
                "n_games": len(per_game_rows),
                "low_time_median_sec": float("nan"),
                "normal_time_median_sec": float("nan"),
                "min_clk_sec": float("nan"),
            },
            "consistency": {
                "overall_mean_sec": float("nan"),
                "overall_median_sec": float("nan"),
                "fastest_move_sec": float("nan"),
                "slowest_move_sec": float("nan"),
                "frac_under_1s": float("nan"),
                "frac_over_15s": float("nan"),
                "per_game_mean_min": float("nan"),
                "per_game_mean_max": float("nan"),
                "per_game_median_min": float("nan"),
                "per_game_median_max": float("nan"),
            },
            "deepest_thinks": [],
        }

    selected_frames: list[pd.DataFrame] = []
    meta_by_gid = {str(g["game_id"]): g for g in per_game_rows}
    for g_info in per_game_rows:
        gid = str(g_info["game_id"])
        g_is_white = 1 if str(g_info["color"]) == "white" else 0
        sub = moves_df[(moves_df["game_id"] == gid) & (moves_df["is_white"] == g_is_white)].copy()
        if not sub.empty:
            selected_frames.append(sub)

    if not selected_frames:
        return _compute_clock_insights(pd.DataFrame(), [], pos_lookup)

    sel_mv = pd.concat(selected_frames, ignore_index=True)
    tc_cats = [str(g.get("time_control_cat", "other")) for g in per_game_rows]
    unique_tc_cats = sorted({c for c in tc_cats if c and c != "other"})
    is_mixed_tc = len(unique_tc_cats) > 1
    dominant_tc_cat = (
        "mixed"
        if is_mixed_tc
        else (unique_tc_cats[0] if unique_tc_cats else "unknown")
    )
    tc_labels = list(dict.fromkeys(str(g.get("time_control_display", g.get("time_control", ""))) for g in per_game_rows))
    tc_labels = [lbl for lbl in tc_labels if lbl]

    def _phase_stats(mask: pd.Series) -> dict[str, Any]:
        vals = sel_mv.loc[mask & sel_mv["think_time_sec"].notna(), "think_time_sec"].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            return {"mean_sec": float("nan"), "median_sec": float("nan"), "n_moves": 0}
        return {
            "mean_sec": float(np.mean(vals)),
            "median_sec": float(np.median(vals)),
            "n_moves": int(len(vals)),
        }

    phases = {
        "opening": _phase_stats(sel_mv["ply"] <= 16),
        "middlegame": _phase_stats((sel_mv["ply"] >= 17) & (sel_mv["ply"] <= 60)),
        "endgame": _phase_stats(sel_mv["ply"] > 60),
    }

    # Time-trouble snapshot (< 30s remaining on the clock).
    clk_valid = sel_mv[sel_mv["clk_sec"].notna()].copy()
    low_mask = clk_valid["clk_sec"] < 30.0
    low_tt = clk_valid.loc[low_mask & clk_valid["think_time_sec"].notna(), "think_time_sec"].to_numpy(dtype=float)
    norm_tt = clk_valid.loc[(~low_mask) & clk_valid["think_time_sec"].notna(), "think_time_sec"].to_numpy(dtype=float)
    games_with_tt = int(clk_valid.loc[low_mask, "game_id"].nunique()) if low_mask.any() else 0
    time_trouble = {
        "n_low_time_moves": int(low_mask.sum()),
        "pct_low_time_moves": float(low_mask.mean()) if len(clk_valid) > 0 else 0.0,
        "games_with_time_trouble": games_with_tt,
        "n_games": int(len(per_game_rows)),
        "low_time_median_sec": float(np.median(low_tt)) if len(low_tt) > 0 else float("nan"),
        "normal_time_median_sec": float(np.median(norm_tt)) if len(norm_tt) > 0 else float("nan"),
        "min_clk_sec": float(clk_valid["clk_sec"].min()) if not clk_valid.empty else float("nan"),
    }

    # Overall consistency & rhythm across all finite player think times.
    all_tt = sel_mv.loc[sel_mv["think_time_sec"].notna(), "think_time_sec"].to_numpy(dtype=float)
    all_tt = all_tt[np.isfinite(all_tt)]
    pg_means = [float(g["avg_think_sec"]) for g in per_game_rows if np.isfinite(g.get("avg_think_sec", np.nan))]
    pg_meds = [float(g["median_think_sec"]) for g in per_game_rows if np.isfinite(g.get("median_think_sec", np.nan))]
    consistency = {
        "overall_mean_sec": float(np.mean(all_tt)) if len(all_tt) > 0 else float("nan"),
        "overall_median_sec": float(np.median(all_tt)) if len(all_tt) > 0 else float("nan"),
        "fastest_move_sec": float(np.min(all_tt)) if len(all_tt) > 0 else float("nan"),
        "slowest_move_sec": float(np.max(all_tt)) if len(all_tt) > 0 else float("nan"),
        "frac_under_1s": float((all_tt < 1.0).mean()) if len(all_tt) > 0 else float("nan"),
        "frac_over_15s": float((all_tt >= 15.0).mean()) if len(all_tt) > 0 else float("nan"),
        "per_game_mean_min": float(min(pg_means)) if pg_means else float("nan"),
        "per_game_mean_max": float(max(pg_means)) if pg_means else float("nan"),
        "per_game_median_min": float(min(pg_meds)) if pg_meds else float("nan"),
        "per_game_median_max": float(max(pg_meds)) if pg_meds else float("nan"),
    }

    # Top 5 longest post-opening "deep think" moments wired directly into the board.
    deep_pool = sel_mv[(sel_mv["ply"] > 10) & sel_mv["think_time_sec"].notna()].copy()
    if len(deep_pool) < 3:
        deep_pool = sel_mv[(sel_mv["ply"] > 6) & sel_mv["think_time_sec"].notna()].copy()
    if deep_pool.empty:
        deep_pool = sel_mv[sel_mv["think_time_sec"].notna()].copy()
    deep_pool = deep_pool.sort_values("think_time_sec", ascending=False).head(5)

    deepest_thinks: list[dict[str, Any]] = []
    for _, r in deep_pool.iterrows():
        gid = str(r["game_id"])
        ply = int(r["ply"])
        move_no = (ply + 1) // 2
        is_w = int(r["is_white"]) == 1
        g_meta = meta_by_gid.get(gid, {})
        pm = pos_lookup.get((gid, ply), {})
        deepest_thinks.append(
            {
                "game_id": gid,
                "color": "white" if is_w else "black",
                "opponent": str(g_meta.get("opponent", "")),
                "ply": ply,
                "move_no": move_no,
                "side_dot": "." if is_w else "...",
                "is_white": is_w,
                "move_san": str(r.get("move_san") or r.get("move_uci") or ""),
                "move_uci": str(r.get("move_uci") or ""),
                "move_label": f"{move_no}{'.' if is_w else '...'} {r.get('move_san') or r.get('move_uci') or ''}",
                "fen_before": str(r.get("fen_before") or ""),
                "fen_after": str(r.get("fen_after") or ""),
                "think_time_sec": float(r["think_time_sec"]),
                "clk_sec": float(r["clk_sec"]) if np.isfinite(r.get("clk_sec", np.nan)) else float("nan"),
                "phase": _ply_phase_label(ply),
                "maia_prob": pm.get("maia_prob", float("nan")),
                "maia_top_san": pm.get("maia_top_san"),
                "maia_top_prob": pm.get("maia_top_prob", float("nan")),
                "maia_rank": pm.get("maia_rank"),
            }
        )

    return {
        "dominant_tc_cat": dominant_tc_cat,
        "tc_labels": tc_labels,
        "is_mixed_tc": is_mixed_tc,
        "phases": phases,
        "time_trouble": time_trouble,
        "consistency": consistency,
        "deepest_thinks": deepest_thinks,
    }


def analyze_pgn_text(
    pgn_text: str,
    bundle: dict[str, Any],
    maia_scorer: MaiaDivergenceScorer | None = None,
    target_username: str | None = None,
    max_games: int = 10,
    top_k_moves: int = 3,
    allow_missing_eval: bool = False,
    source: str = "auto",
    stockfish_status: dict[str, Any] | None = None,
    custom_elo_calibrator: Callable[[float, str], float] | None = None,
) -> dict[str, Any]:
    """Run end-to-end v2.5 inference on single- or multi-game PGN text."""
    parsed = parse_pgn_text(
        pgn_text,
        allow_missing_eval=allow_missing_eval,
        source=source,
        custom_elo_calibrator=custom_elo_calibrator,
    )
    if not parsed["ok"]:
        return {
            "ok": False,
            "error_message": parsed["error_message"],
            "warnings": parsed["warnings"],
            "audit": parsed["audit"],
        }

    moves_df = parsed["moves_df"]
    scorer = maia_scorer if maia_scorer is not None else MaiaDivergenceScorer(cache_path=None)

    # Aggregate all player-games in the parsed PGN using the exact v2.5 feature pipeline.
    pg_df, _post_moves, maia_status = aggregate_v25_player_games(
        moves_df,
        min_ply=11,
        maia_scorer=scorer,
    )
    scored_df = score_v25_player_games(bundle, pg_df)
    combined_df = pg_df.merge(
        scored_df[["game_id", "color", "bot_score", "is_flagged"]],
        on=["game_id", "color"],
        how="left",
    )

    # Resolve players case-insensitively while preserving original display casing.
    combined_df["_user_lower"] = combined_df["player_username"].astype(str).str.strip().str.lower()
    user_counts = (
        combined_df.groupby("_user_lower", sort=False)["player_username"]
        .agg(display="first", count="size")
        .reset_index()
        .sort_values(["count", "display"], ascending=[False, True])
    )
    available_players = list(user_counts["display"])

    selected_lower: str
    if target_username and target_username.strip().lower() in set(user_counts["_user_lower"]):
        selected_lower = target_username.strip().lower()
    else:
        # In a 1-game PGN, default to White for predictability; otherwise most-frequent player.
        if len(parsed["games_meta"]) == 1:
            selected_lower = str(parsed["games_meta"][0]["white"]).strip().lower()
            if selected_lower not in set(user_counts["_user_lower"]):
                selected_lower = str(user_counts["_user_lower"].iloc[0])
        else:
            selected_lower = str(user_counts["_user_lower"].iloc[0])

    user_pg = (
        combined_df[combined_df["_user_lower"] == selected_lower]
        .copy()
        .iloc[: max(1, min(10, int(max_games)))]
        .reset_index(drop=True)
    )
    selected_player = str(user_pg["player_username"].iloc[0])

    # Damped Bayesian log-odds rollup using train prior & val-tuned alpha from frozen bundle.
    prior_prob = float(bundle["prior_bot_rate"])
    damping_alpha = float(bundle["damping_alpha"])
    acct_df = aggregate_account_scores(
        user_pg,
        prior_prob=prior_prob,
        score_col="bot_score",
        max_games=max_games,
        damping=damping_alpha,
    )
    acct_row = acct_df.iloc[0].to_dict()

    # Compute train-calibrated Elo-band z-scores for diagnostic comparisons.
    ipr_z_df = bundle["ipr_normalizer"].transform(user_pg)
    inv_z_df = bundle["inv_complexity_normalizer"].transform(user_pg)

    # Build per-game metadata table and full move lists for the clickable board.
    meta_by_id = {m["game_id"]: m for m in parsed["games_meta"]}
    per_game_rows: list[dict[str, Any]] = []
    for i, g in user_pg.iterrows():
        gid = str(g["game_id"])
        meta = meta_by_id.get(gid, {})
        color = str(g["color"])
        is_w_int = 1 if color == "white" else 0
        opp_name = meta.get("black" if color == "white" else "white", "")
        tc_raw = str(meta.get("time_control", ""))
        tc_cat = str(meta.get("time_control_cat") or "other")
        tc_display = _format_time_control_label(tc_raw, tc_cat)

        # Pull move-level clock and rating stats directly from moves_df for this player-game.
        g_mv = moves_df[(moves_df["game_id"] == gid) & (moves_df["is_white"] == is_w_int)].copy()
        if not g_mv.empty:
            first_row = g_mv.iloc[0]
            raw_p_elo = float(first_row["raw_player_elo"]) if "raw_player_elo" in g_mv.columns and np.isfinite(first_row["raw_player_elo"]) else float("nan")
            mapped_p_elo = float(first_row["mapped_player_elo"]) if "mapped_player_elo" in g_mv.columns and np.isfinite(first_row["mapped_player_elo"]) else float("nan")
            opp_elo = float(first_row["opponent_elo"]) if "opponent_elo" in g_mv.columns and np.isfinite(first_row["opponent_elo"]) else float("nan")
            tt_vals = g_mv["think_time_sec"].to_numpy(dtype=float)
            tt_finite = tt_vals[np.isfinite(tt_vals)]
            avg_think = float(np.mean(tt_finite)) if len(tt_finite) > 0 else float("nan")
            med_think = float(np.median(tt_finite)) if len(tt_finite) > 0 else float("nan")
            n_moves_total = int(len(g_mv))
            low_tt_lt30 = int((g_mv["clk_sec"].notna() & (g_mv["clk_sec"] < 30.0)).sum())

            # Longest post-opening think in this game (fallback to all moves if very short).
            lt_pool = g_mv[(g_mv["ply"] > 10) & g_mv["think_time_sec"].notna()]
            if lt_pool.empty:
                lt_pool = g_mv[g_mv["think_time_sec"].notna()]
            if not lt_pool.empty:
                lt_row = lt_pool.sort_values("think_time_sec", ascending=False).iloc[0]
                lt_ply = int(lt_row["ply"])
                lt_sec = float(lt_row["think_time_sec"])
                lt_san = str(lt_row.get("move_san") or lt_row.get("move_uci") or "")
                lt_dot = "." if is_w_int == 1 else "..."
                lt_label = f"{(lt_ply + 1) // 2}{lt_dot} {lt_san} ({lt_sec:.1f}s)"
            else:
                lt_ply, lt_sec, lt_label = -1, float("nan"), "n/a"
        else:
            raw_p_elo = mapped_p_elo = opp_elo = float("nan")
            avg_think = med_think = lt_sec = float("nan")
            n_moves_total = low_tt_lt30 = 0
            lt_ply, lt_label = -1, "n/a"

        per_game_rows.append(
            {
                "game_id": gid,
                "site_url": meta.get("site_url", ""),
                "color": color,
                "opponent": opp_name,
                "opponent_elo": opp_elo,
                "player_elo": float(g["player_elo"]) if np.isfinite(g["player_elo"]) else float("nan"),
                "raw_player_elo": raw_p_elo,
                "mapped_player_elo": mapped_p_elo,
                "elo_band": str(g["elo_band"]),
                "time_control": tc_raw,
                "time_control_cat": tc_cat,
                "time_control_display": tc_display,
                "result": meta.get("result", ""),
                "player_result_label": _player_result_label(str(meta.get("result", "")), color),
                "has_eval": bool(meta.get("has_eval", True)),
                "bot_score": float(g["bot_score"]),
                "n_moves_total": n_moves_total,
                "n_moves_post_open": int(g["n_moves_post_open"]),
                "n_crit_moves": int(g["n_crit_moves"]),
                "avg_think_sec": avg_think,
                "median_think_sec": med_think,
                "longest_think_sec": lt_sec,
                "longest_think_ply": lt_ply,
                "longest_think_label": lt_label,
                "low_time_moves_lt30": low_tt_lt30,
                "frac_moves_under_1s": float(g["frac_moves_under_1s"]) if np.isfinite(g["frac_moves_under_1s"]) else float("nan"),
                "think_time_entropy": float(g["think_time_entropy"]) if np.isfinite(g["think_time_entropy"]) else float("nan"),
                "crit_cpl_mean": float(g["crit_cpl_mean"]) if np.isfinite(g["crit_cpl_mean"]) else float("nan"),
                "crit_cpl_mean_z": float(ipr_z_df.loc[i, "crit_cpl_mean_z"]) if "crit_cpl_mean_z" in ipr_z_df.columns else float("nan"),
                "maia_mean_prob": float(g["maia_mean_prob"]) if np.isfinite(g.get("maia_mean_prob", np.nan)) else float("nan"),
                "maia_inhuman_count": float(g["maia_inhuman_count"]) if np.isfinite(g.get("maia_inhuman_count", np.nan)) else float("nan"),
                "n_maia_scored": int(g.get("n_maia_scored", 0)),
                "positional_maia_mean_prob": float("nan"),
                "positional_maia_top1_rate": float("nan"),
                "positional_maia_top3_rate": float("nan"),
                "positional_maia_n_scored": 0,
            }
        )

    # Determine eval coverage early so clock-only games can unlock descriptive positional Maia.
    eval_coverage = str(parsed.get("has_eval_coverage", "full"))
    is_limited_eval = eval_coverage != "full"

    # Optional descriptive positional Maia insights for clock-only games (never touches model features).
    positional_maia = (
        _compute_positional_maia_insights(moves_df, per_game_rows, scorer, max_total_positions=40)
        if is_limited_eval
        else {
            "available": False,
            "model_name": None,
            "n_scored": 0,
            "mean_prob": float("nan"),
            "top1_match_rate": float("nan"),
            "top3_match_rate": float("nan"),
            "surprising_count": 0,
            "surprising_rate": float("nan"),
            "per_game": {},
            "most_natural_moves": [],
            "most_surprising_moves": [],
            "by_game_ply": {},
        }
    )
    pos_maia_by_gp: dict[tuple[str, int], dict[str, Any]] = positional_maia.get("by_game_ply") or {}
    pos_maia_pg: dict[str, dict[str, Any]] = positional_maia.get("per_game") or {}
    for g_row in per_game_rows:
        pm_g = pos_maia_pg.get(g_row["game_id"])
        if pm_g:
            g_row["positional_maia_mean_prob"] = float(pm_g["mean_prob"])
            g_row["positional_maia_top1_rate"] = float(pm_g["top1_rate"])
            g_row["positional_maia_top3_rate"] = float(pm_g["top3_rate"])
            g_row["positional_maia_n_scored"] = int(pm_g["n_scored"])

    # Rich clock-phase, time-trouble, consistency, and deep-think analytics.
    clock_insights = _compute_clock_insights(moves_df, per_game_rows, pos_maia_by_gp=pos_maia_by_gp)

    # Sort games for highlight selection (highest single-game score first; longest game tie-break in clock-only).
    top_game_info = max(
        per_game_rows,
        key=lambda r: (r["bot_score"], r["n_moves_total"] if is_limited_eval else 0),
    )
    top_gid = top_game_info["game_id"]
    top_color = top_game_info["color"]
    top_is_white = 1 if top_color == "white" else 0
    top_band = top_game_info["elo_band"]

    # Annotate move-level eval signals + sharp-critical flags on the full game before slicing.
    full_mv = moves_df[moves_df["game_id"] == top_gid].copy()
    annotated_mv = annotate_inverse_complexity_flags(annotate_move_eval_signals(full_mv))
    player_mv = annotated_mv[annotated_mv["is_white"] == top_is_white].copy()

    # Attach live Maia probabilities + top human move SAN for each highlighted position.
    maia_available = bool(maia_status.get("available", False))
    top_moves_out: list[dict[str, Any]] = []
    top_maia_by_ply: dict[int, dict[str, Any]] = {}

    if not is_limited_eval:
        top_moves_df = select_anomalous_moves(player_mv, top_k=top_k_moves)
        for _, m in top_moves_df.iterrows():
            ply = int(m["ply"])
            move_no = (ply + 1) // 2
            is_w = int(m["is_white"]) == 1
            fen_before = str(m.get("fen_before") or "")
            move_uci = str(m.get("move_uci") or "")
            move_san = str(m.get("move_san") or move_uci)

            maia_prob = float("nan")
            maia_top_san: str | None = None
            maia_top_prob = float("nan")
            if maia_available and fen_before and move_uci and np.isfinite(m.get("eval_cp", np.nan)):
                maia_prob, maia_top_san, maia_top_prob = _maia_move_detail(
                    scorer, fen_before, move_uci, top_band
                )

            cpl_cp = float(m["cpl_cp"]) if np.isfinite(m.get("cpl_cp", np.nan)) else float("nan")
            prev_eval = float(m["prev_eval"]) if np.isfinite(m.get("prev_eval", np.nan)) else float("nan")
            eval_after = float(m["eval_cp"]) if np.isfinite(m.get("eval_cp", np.nan)) else float("nan")
            tt = float(m["think_time_sec"]) if np.isfinite(m.get("think_time_sec", np.nan)) else float("nan")
            prev_delta = float(m["prev_eval_delta_cp"]) if np.isfinite(m.get("prev_eval_delta_cp", np.nan)) else float("nan")

            top_maia_by_ply[ply] = {
                "maia_prob": maia_prob,
                "maia_top_san": maia_top_san,
                "maia_top_prob": maia_top_prob,
                "anomaly_reason": str(m.get("anomaly_reason", "")),
            }

            top_moves_out.append(
                {
                    "game_id": top_gid,
                    "site_url": top_game_info.get("site_url", ""),
                    "color": top_color,
                    "ply": ply,
                    "move_no": move_no,
                    "side_dot": "." if is_w else "...",
                    "is_white": is_w,
                    "move_uci": move_uci,
                    "move_san": move_san,
                    "fen_before": fen_before,
                    "fen_after": str(m.get("fen_after") or ""),
                    "prev_eval": prev_eval,
                    "eval_cp": eval_after,
                    "cpl_cp": cpl_cp,
                    "cpl_pawns": cpl_cp / 100.0 if np.isfinite(cpl_cp) else float("nan"),
                    "prev_eval_delta_cp": prev_delta,
                    "think_time_sec": tt,
                    "is_critical": bool(m.get("is_critical", False)),
                    "is_sharp_critical": bool(m.get("is_sharp_critical", False)),
                    "anomaly_reason": str(m.get("anomaly_reason", "")),
                    "maia_prob": maia_prob,
                    "maia_top_san": maia_top_san,
                    "maia_top_prob": maia_top_prob,
                    "maia_model_name": MAIA_ELO_BAND_TO_MODEL.get(top_band, MAIA_ELO_BAND_TO_MODEL["unknown"]),
                }
            )
    else:
        # Clock-only standout moments: pick up to 3 informative positions from the top game
        # (deepest think + most surprising positional Maia + most natural positional Maia,
        # falling back to top 3 deepest thinks when Maia weights are unavailable).
        standout_keys: list[tuple[int, str]] = []
        seen_plies: set[int] = set()

        def _add_standout(ply_val: int, reason: str) -> None:
            if ply_val not in seen_plies and len(standout_keys) < top_k_moves:
                seen_plies.add(ply_val)
                standout_keys.append((ply_val, reason))

        top_deep = [d for d in clock_insights["deepest_thinks"] if d["game_id"] == top_gid]
        if top_deep:
            _add_standout(int(top_deep[0]["ply"]), "Deepest think")
        if positional_maia.get("available"):
            for s in positional_maia.get("most_surprising_moves", []):
                if s["game_id"] == top_gid:
                    _add_standout(int(s["ply"]), "Most surprising human choice")
                    break
            for n in positional_maia.get("most_natural_moves", []):
                if n["game_id"] == top_gid:
                    _add_standout(int(n["ply"]), "Most natural human choice")
                    break
        for d in top_deep[1:]:
            _add_standout(int(d["ply"]), "Long think")
        if len(standout_keys) < top_k_moves:
            extra_p = player_mv[player_mv["think_time_sec"].notna()].sort_values("think_time_sec", ascending=False)
            for _, er in extra_p.iterrows():
                _add_standout(int(er["ply"]), "Long think")

        pm_by_ply = {int(m["ply"]): m for _, m in player_mv.iterrows()}
        for ply, reason in standout_keys:
            m = pm_by_ply.get(ply)
            if m is None:
                continue
            move_no = (ply + 1) // 2
            is_w = int(m["is_white"]) == 1
            pm_info = pos_maia_by_gp.get((top_gid, ply), {})
            tt = float(m["think_time_sec"]) if np.isfinite(m.get("think_time_sec", np.nan)) else float("nan")
            top_maia_by_ply[ply] = {
                "maia_prob": pm_info.get("maia_prob", float("nan")),
                "maia_top_san": pm_info.get("maia_top_san"),
                "maia_top_prob": pm_info.get("maia_top_prob", float("nan")),
                "maia_rank": pm_info.get("maia_rank"),
                "is_positional_maia": bool(pm_info),
                "anomaly_reason": reason,
            }
            top_moves_out.append(
                {
                    "game_id": top_gid,
                    "site_url": top_game_info.get("site_url", ""),
                    "color": top_color,
                    "ply": ply,
                    "move_no": move_no,
                    "side_dot": "." if is_w else "...",
                    "is_white": is_w,
                    "move_uci": str(m.get("move_uci") or ""),
                    "move_san": str(m.get("move_san") or m.get("move_uci") or ""),
                    "fen_before": str(m.get("fen_before") or ""),
                    "fen_after": str(m.get("fen_after") or ""),
                    "prev_eval": float("nan"),
                    "eval_cp": float("nan"),
                    "cpl_cp": float("nan"),
                    "cpl_pawns": float("nan"),
                    "prev_eval_delta_cp": float("nan"),
                    "think_time_sec": tt,
                    "is_critical": False,
                    "is_sharp_critical": False,
                    "is_deep_think": reason in {"Deepest think", "Long think"},
                    "is_positional_maia": bool(pm_info),
                    "anomaly_reason": reason,
                    "maia_prob": pm_info.get("maia_prob", float("nan")),
                    "maia_top_san": pm_info.get("maia_top_san"),
                    "maia_top_prob": pm_info.get("maia_top_prob", float("nan")),
                    "maia_rank": pm_info.get("maia_rank"),
                    "maia_model_name": positional_maia.get("model_name")
                    or MAIA_ELO_BAND_TO_MODEL.get(top_band, MAIA_ELO_BAND_TO_MODEL["unknown"]),
                }
            )

    # Track deepest-think plies per game for quick-jump markers in the interactive board.
    deep_plies_by_gid: dict[str, set[int]] = {}
    for d in clock_insights["deepest_thinks"]:
        deep_plies_by_gid.setdefault(str(d["game_id"]), set()).add(int(d["ply"]))
    for g_row in per_game_rows:
        if g_row["longest_think_ply"] > 0:
            deep_plies_by_gid.setdefault(g_row["game_id"], set()).add(int(g_row["longest_think_ply"]))

    # Build full move lists for every game of the selected player (for interactive move board).
    game_moves_by_id: dict[str, list[dict[str, Any]]] = {}
    for g_info in per_game_rows:
        gid = g_info["game_id"]
        g_is_white = 1 if g_info["color"] == "white" else 0
        g_full = moves_df[moves_df["game_id"] == gid].copy()
        if g_full.empty:
            continue
        g_ann = annotate_inverse_complexity_flags(annotate_move_eval_signals(g_full))
        # Match top_moves for the top game; for other games flag top-3 standout player moves locally.
        if gid == top_gid:
            g_top_plies = {m["ply"] for m in top_moves_out}
            g_reason_by_ply = {m["ply"]: m["anomaly_reason"] for m in top_moves_out}
        elif not is_limited_eval:
            g_p_mv = g_ann[g_ann["is_white"] == g_is_white].copy()
            g_sel = select_anomalous_moves(g_p_mv, top_k=top_k_moves)
            g_top_plies = {int(r["ply"]) for _, r in g_sel.iterrows()} if not g_sel.empty else set()
            g_reason_by_ply = (
                {int(r["ply"]): str(r.get("anomaly_reason", "")) for _, r in g_sel.iterrows()}
                if not g_sel.empty
                else {}
            )
        else:
            g_top_plies = set(deep_plies_by_gid.get(gid, set()))
            g_reason_by_ply = {p: "Deep think" for p in g_top_plies}

        mv_list: list[dict[str, Any]] = []
        for _, m in g_ann.sort_values("ply").iterrows():
            ply = int(m["ply"])
            move_no = (ply + 1) // 2
            is_w = int(m["is_white"]) == 1
            cpl_cp = float(m["cpl_cp"]) if np.isfinite(m.get("cpl_cp", np.nan)) else float("nan")
            prev_eval = float(m["prev_eval"]) if np.isfinite(m.get("prev_eval", np.nan)) else float("nan")
            eval_after = float(m["eval_cp"]) if np.isfinite(m.get("eval_cp", np.nan)) else float("nan")
            tt = float(m["think_time_sec"]) if np.isfinite(m.get("think_time_sec", np.nan)) else float("nan")
            maia_extra = dict(top_maia_by_ply.get(ply, {})) if gid == top_gid else {}
            pm_extra = pos_maia_by_gp.get((gid, ply))
            if pm_extra:
                maia_extra.update(pm_extra)

            mv_list.append(
                {
                    "game_id": gid,
                    "ply": ply,
                    "move_no": move_no,
                    "side_dot": "." if is_w else "...",
                    "is_white": is_w,
                    "is_selected_player_move": int(m["is_white"]) == g_is_white,
                    "player_username": str(m.get("player_username", "")),
                    "move_uci": str(m.get("move_uci") or ""),
                    "move_san": str(m.get("move_san") or m.get("move_uci") or ""),
                    "fen_before": str(m.get("fen_before") or ""),
                    "fen_after": str(m.get("fen_after") or ""),
                    "prev_eval": prev_eval,
                    "eval_cp": eval_after,
                    "cpl_cp": cpl_cp,
                    "cpl_pawns": cpl_cp / 100.0 if np.isfinite(cpl_cp) else float("nan"),
                    "think_time_sec": tt,
                    "is_critical": bool(m.get("is_critical", False)),
                    "is_sharp_critical": bool(m.get("is_sharp_critical", False)),
                    "is_deep_think": ply in deep_plies_by_gid.get(gid, set()),
                    "is_top_move": ply in g_top_plies,
                    "anomaly_reason": g_reason_by_ply.get(ply, maia_extra.get("anomaly_reason", "")),
                    "maia_prob": maia_extra.get("maia_prob", float("nan")),
                    "maia_top_san": maia_extra.get("maia_top_san"),
                    "maia_top_prob": maia_extra.get("maia_top_prob", float("nan")),
                    "maia_rank": maia_extra.get("maia_rank"),
                    "is_maia_top1": bool(maia_extra.get("is_maia_top1", False)),
                    "is_maia_top3": bool(maia_extra.get("is_maia_top3", False)),
                    "is_positional_maia": bool(maia_extra.get("is_positional_maia", False)),
                }
            )
        game_moves_by_id[gid] = mv_list

    # Summarize Elo mapping and OOD / limited-eval status across the selected player's games.
    sel_moves = moves_df[
        (moves_df["player_username"].astype(str).str.strip().str.lower() == selected_lower)
        & (moves_df["game_id"].isin({g["game_id"] for g in per_game_rows}))
    ]
    sel_game_first = sel_moves.drop_duplicates(subset=["game_id"])
    raw_elos = sel_game_first["raw_player_elo"].to_numpy(dtype=float) if "raw_player_elo" in sel_game_first.columns else np.array([])
    mapped_elos = sel_game_first["mapped_player_elo"].to_numpy(dtype=float) if "mapped_player_elo" in sel_game_first.columns else np.array([])
    offsets = sel_game_first["elo_offset_applied"].to_numpy(dtype=float) if "elo_offset_applied" in sel_game_first.columns else np.array([])

    raw_mean = float(np.nanmean(raw_elos)) if np.isfinite(raw_elos).any() else float("nan")
    mapped_mean = float(np.nanmean(mapped_elos)) if np.isfinite(mapped_elos).any() else float("nan")
    offset_mean = float(np.nanmean(offsets)) if np.isfinite(offsets).any() else 0.0
    is_ood = bool(sel_game_first["is_ood_source"].any()) if "is_ood_source" in sel_game_first.columns else False

    def _mode_str(col: str, fallback: str) -> str:
        if col not in sel_game_first.columns or sel_game_first.empty:
            return fallback
        modes = sel_game_first[col].dropna().astype(str).mode()
        return str(modes.iloc[0]) if not modes.empty else fallback

    elo_mapping_summary = {
        "source": str(parsed.get("source_detected", "pgn")),
        "is_out_of_distribution": is_ood,
        "ood_badge": OOD_BADGE_TEXT if is_ood else None,
        "raw_mean_elo": raw_mean,
        "mapped_mean_elo": mapped_mean,
        "mean_offset_applied": offset_mean,
        "raw_elo_band": _mode_str("raw_elo_band", assign_elo_band(raw_mean)),
        "mapped_elo_band": str(acct_row.get("primary_elo_band", "unknown")),
        "confidence_tier": _mode_str("elo_confidence_tier", "native_in_distribution"),
        "near_band_boundary": bool(sel_game_first["near_band_boundary"].any()) if "near_band_boundary" in sel_game_first.columns else False,
        "time_control_category": _mode_str("elo_tc_category", "default"),
        "calibration_mode": _mode_str("elo_calibration_mode", "native"),
        "has_eval_coverage": eval_coverage,
        "is_limited_eval": is_limited_eval,
        "limited_eval_badge": LIMITED_EVAL_BADGE_TEXT if is_limited_eval else None,
        "stockfish_status": stockfish_status,
    }

    # Account-mean summary metrics across the selected player's games.
    def _mean_col(frame: pd.DataFrame, col: str) -> float:
        if col not in frame.columns:
            return float("nan")
        vals = frame[col].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        return float(np.mean(vals)) if len(vals) > 0 else float("nan")

    account_metrics = {
        "think_time_entropy": _mean_col(user_pg, "think_time_entropy"),
        "think_time_lag1_autocorr": _mean_col(user_pg, "think_time_lag1_autocorr"),
        "complexity_time_corr": _mean_col(user_pg, "complexity_time_corr"),
        "think_time_median": _mean_col(user_pg, "think_time_median"),
        "frac_moves_under_1s": _mean_col(user_pg, "frac_moves_under_1s"),
        "clock_pressure_shift": _mean_col(user_pg, "clock_pressure_shift"),
        "frac_sharp_crit_under_2s": _mean_col(user_pg, "frac_sharp_crit_under_2s"),
        "trivial_vs_crit_time_ratio": _mean_col(user_pg, "trivial_vs_crit_time_ratio"),
        "frac_sharp_crit_under_2s_z": _mean_col(inv_z_df, "frac_sharp_crit_under_2s_z"),
        "trivial_vs_crit_time_ratio_z": _mean_col(inv_z_df, "trivial_vs_crit_time_ratio_z"),
        "cpl_mean": _mean_col(user_pg, "cpl_mean"),
        "cpl_mean_z": _mean_col(ipr_z_df, "cpl_mean_z"),
        "crit_cpl_mean": _mean_col(user_pg, "crit_cpl_mean"),
        "crit_cpl_mean_z": _mean_col(ipr_z_df, "crit_cpl_mean_z"),
        "crit_frac_cpl_le_10": _mean_col(user_pg, "crit_frac_cpl_le_10"),
        "crit_frac_cpl_le_10_z": _mean_col(ipr_z_df, "crit_frac_cpl_le_10_z"),
        "maia_mean_prob": _mean_col(user_pg, "maia_mean_prob"),
        "maia_inhuman_rate": _mean_col(user_pg, "maia_inhuman_rate"),
        "maia_inhuman_count": float(user_pg["maia_inhuman_count"].fillna(0.0).sum())
        if "maia_inhuman_count" in user_pg.columns
        else 0.0,
        "n_maia_scored": int(user_pg["n_maia_scored"].fillna(0).sum())
        if "n_maia_scored" in user_pg.columns
        else 0,
        "n_moves_post_open": int(user_pg["n_moves_post_open"].sum()),
        "n_crit_moves": int(user_pg["n_crit_moves"].sum()),
    }

    # Keep top-level mean_elo aligned with mapped_mean_elo (fixing raw-vs-mapped display drift).
    display_mean_elo = mapped_mean if np.isfinite(mapped_mean) else _mean_col(user_pg, "player_elo")

    return {
        "ok": True,
        "selected_player": selected_player,
        "available_players": available_players,
        "primary_elo_band": str(acct_row.get("primary_elo_band", "unknown")),
        "mean_elo": display_mean_elo,
        "n_games_used": int(acct_row["n_games_used"]),
        "n_games_available": int(acct_row["n_games_available"]),
        "account_prob": float(acct_row["account_prob"]),
        "account_log_odds": float(acct_row["account_log_odds"]),
        "mean_game_prob": float(acct_row["mean_game_prob"]),
        "max_game_prob": float(acct_row["max_game_prob"]),
        "single_game_score": float(top_game_info["bot_score"]),
        "prior_bot_rate": prior_prob,
        "damping_alpha": damping_alpha,
        "account_metrics": account_metrics,
        "per_game": per_game_rows,
        "top_game_id": top_gid,
        "top_game_color": top_color,
        "top_moves": top_moves_out,
        "top_game_moves": game_moves_by_id.get(top_gid, []),
        "game_moves_by_id": game_moves_by_id,
        "clock_insights": clock_insights,
        "positional_maia": positional_maia,
        "elo_mapping": elo_mapping_summary,
        "maia_status": maia_status,
        "audit": parsed["audit"],
        "warnings": parsed["warnings"],
    }
