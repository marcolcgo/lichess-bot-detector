"""Minimal command-line wrapper around the frozen v2.5 Chess BOT Detector.

Examples:
    python -m src.cli --username BattleBornThe1st --max-games 5
    python -m src.cli --pgn path/to/game.pgn --technical
    python -m src.cli --demo human2500
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from src.chesscom_client import (
    ChessComAPIError,
    enrich_pgn_with_stockfish,
    fetch_chesscom_games,
)
from src.v25_explainer import build_plain_english_report, format_plain_english_cli
from src.v25_inference import (
    LichessAPIError,
    analyze_pgn_text,
    build_live_maia_scorer,
    fetch_lichess_games_pgn,
    load_v25_bundle,
)
from src.v25_samples import SAMPLE_DEMOS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the v2.5 Chess BOT Detector and print a plain-English report."
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--username", type=str, help="Lichess username to fetch and analyze.")
    src_group.add_argument("--chesscom", type=str, help="Chess.com username to fetch and analyze (experimental OOD).")
    src_group.add_argument("--pgn", type=Path, help="Path to a local single- or multi-game PGN file.")
    src_group.add_argument(
        "--demo",
        choices=tuple(SAMPLE_DEMOS.keys()),
        help="Run a built-in held-out test sample without hitting an external API.",
    )
    parser.add_argument(
        "--time-control",
        choices=("bullet", "blitz", "rapid", "classical"),
        default=None,
        help="Optional live time-control filter for Chess.com lookups.",
    )
    parser.add_argument(
        "--stockfish-eval",
        action="store_true",
        help="Optional: enrich games missing %%eval using a locally installed Stockfish binary.",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=5,
        help="Maximum recent games to analyze (1–10; default: 5).",
    )
    parser.add_argument(
        "--player",
        type=str,
        default=None,
        help="Optional player name to inspect inside a PGN file.",
    )
    parser.add_argument(
        "--technical",
        action="store_true",
        help="Append z-scores, timing entropy, and Bayesian log-odds details.",
    )
    parser.add_argument(
        "--no-maia-download",
        action="store_true",
        help="Skip downloading missing Maia ONNX weights (use local cache only).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    max_games = max(1, min(10, int(args.max_games)))
    target_user = args.player
    source = "auto"
    allow_missing_eval = False
    stockfish_status = None

    if args.demo:
        demo = SAMPLE_DEMOS[args.demo]
        pgn_text = demo["pgn"]
        target_user = target_user or demo["target_username"]
        source = "lichess"
        max_games = 10
    elif args.username:
        try:
            pgn_text = fetch_lichess_games_pgn(args.username, max_games=max_games)
        except LichessAPIError as exc:
            print(f"Error: {exc.user_message}", file=sys.stderr)
            return 1
        target_user = target_user or args.username.strip()
        source = "lichess"
    elif args.chesscom:
        try:
            cc_payload = fetch_chesscom_games(
                args.chesscom,
                max_games=max_games,
                time_control=args.time_control,
            )
        except ChessComAPIError as exc:
            print(f"Error: {exc.user_message}", file=sys.stderr)
            return 1
        pgn_text = cc_payload["pgn_text"]
        if args.stockfish_eval:
            pgn_text, stockfish_status = enrich_pgn_with_stockfish(pgn_text, enabled=True)
            print(f"[Note] {stockfish_status['message']}")
        target_user = target_user or cc_payload["username"]
        source = "chesscom"
        allow_missing_eval = True
    else:
        pgn_path: Path = args.pgn
        if not pgn_path.exists():
            print(f"Error: PGN file not found: {pgn_path}", file=sys.stderr)
            return 1
        pgn_text = pgn_path.read_text(encoding="utf-8", errors="replace")

    bundle = load_v25_bundle()
    maia_scorer, maia_status = build_live_maia_scorer(auto_download=not args.no_maia_download)
    if not maia_status.get("available", False):
        print(f"[Note] {maia_status['message']}")

    result = analyze_pgn_text(
        pgn_text=pgn_text,
        bundle=bundle,
        maia_scorer=maia_scorer,
        target_username=target_user,
        max_games=max_games,
        allow_missing_eval=allow_missing_eval,
        source=source,
        stockfish_status=stockfish_status,
    )
    if not result["ok"]:
        print(f"Error: {result['error_message']}", file=sys.stderr)
        for w in result.get("warnings", []):
            print(f"Warning: {w}", file=sys.stderr)
        return 1

    report = build_plain_english_report(result, bundle)
    print(format_plain_english_cli(report, show_technical=bool(args.technical)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
