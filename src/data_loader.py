"""Reusable streaming PGN (.pgn.zst) loading and game-level filtering helpers."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Iterator

import chess.pgn
import pandas as pd
import zstandard as zstd

# Only keep decisive or drawn games; "*" marks unfinished or truncated games.
VALID_RESULTS = frozenset({"1-0", "0-1", "1/2-1/2"})


def stream_pgn_games(
    path: Path,
    state: dict | None = None,
    max_games: int | None = None,
) -> Iterator[chess.pgn.Game]:
    """Stream games from a .pgn.zst file without decompressing it to disk.

    If decompression ends early (common with truncated sample downloads), the
    exception message is saved to ``state["error"]`` and iteration stops cleanly.
    """
    path = Path(path)
    dctx = zstd.ZstdDecompressor()
    with path.open("rb") as fh:
        # closefd=False keeps the outer `with` block responsible for closing `fh`.
        with dctx.stream_reader(fh, closefd=False) as reader:
            text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
            count = 0
            try:
                while max_games is None or count < max_games:
                    game = chess.pgn.read_game(text_stream)
                    if game is None:
                        break
                    count += 1
                    yield game
            except (zstd.ZstdError, EOFError, OSError) as exc:
                if state is not None:
                    state["error"] = f"{type(exc).__name__}: {exc}"


def parse_game_row(game: chess.pgn.Game, idx: int) -> dict | None:
    """Extract a summary dict for one complete game, or None if invalid/truncated."""
    headers = game.headers
    result = headers.get("Result", "")

    n_moves = 0
    clk_moves = 0
    eval_moves = 0
    last_comments: list[str] = []

    node = game.next()
    while node is not None:
        n_moves += 1
        # chess >= 2.x stores PGN comments as a list on `node.comments`.
        if node.comments:
            last_comments = node.comments
            joined = " ".join(node.comments)
            if "%clk" in joined:
                clk_moves += 1
            if "%eval" in joined:
                eval_moves += 1
        node = node.next()

    # A byte-truncated file can cut off mid-comment without raising ZstdError,
    # leaving a raw newline in the last comment alongside a valid Result header.
    cut_mid_comment = any("\n" in c for c in last_comments)
    if game.errors or result not in VALID_RESULTS or n_moves == 0 or cut_mid_comment:
        return None

    # Keep a unique game_id so train/val/test splits can group by game and avoid leakage.
    site = headers.get("Site", "")
    game_id = site.rstrip("/").split("/")[-1] if "lichess.org" in site else f"game_{idx}"

    return {
        "game_id": game_id,
        "Result": result,
        "WhiteTitle": headers.get("WhiteTitle"),
        "BlackTitle": headers.get("BlackTitle"),
        "TimeControl": headers.get("TimeControl"),
        "WhiteElo": headers.get("WhiteElo"),
        "BlackElo": headers.get("BlackElo"),
        "n_moves": n_moves,
        "clk_moves": clk_moves,
        "eval_moves": eval_moves,
        "has_clk": clk_moves > 0,
        "has_eval": eval_moves > 0,
    }


def load_games_summary(
    path: Path,
    max_games: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Stream and parse games from a .pgn.zst file into a summary DataFrame.

    Returns ``(games_df, stats)`` where ``stats`` records total games seen,
    complete games kept, skipped games, and any truncation error message.
    """
    stream_state: dict[str, str | None] = {"error": None}
    rows: list[dict] = []
    total_seen = 0
    skipped = 0

    for idx, game in enumerate(stream_pgn_games(path, state=stream_state, max_games=max_games)):
        total_seen += 1
        row = parse_game_row(game, idx)
        if row is None:
            skipped += 1
            continue
        rows.append(row)

    # If decompression failed mid-stream, drop the final parsed game as a precaution.
    if stream_state["error"] and rows:
        rows.pop()
        skipped += 1

    games_df = pd.DataFrame(rows)
    stats = {
        "total_seen": total_seen,
        "complete": len(games_df),
        "skipped": skipped,
        "truncation_error": stream_state["error"],
    }
    return games_df, stats
