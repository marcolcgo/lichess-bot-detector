"""Move-level preprocessing, feature extraction, and leakage-free splitting."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import re

import chess.pgn
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.data_loader import VALID_RESULTS, stream_pgn_games

# Regexes for extracting Lichess PGN comment annotations.
_CLK_RE = re.compile(r"%clk\s+(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)")
_EVAL_RE = re.compile(r"%eval\s+(#?-?\d+(?:\.\d+)?)")


def parse_time_control(time_control: str | None) -> tuple[float, float, str]:
    """Parse a PGN TimeControl string like ``"180+2"`` or ``"180"`` into ``(base_sec, inc_sec, category)``.

    Chess.com PGNs omit ``+0`` for zero-increment live games (e.g., ``"600"``),
    so plain non-negative numbers are treated as ``(base_sec, 0.0)``. Returns
    ``(np.nan, np.nan, "other")`` for missing, unlimited (``"-"``), daily
    (``"1/86400"``), or malformed values.
    """
    if not time_control:
        return np.nan, np.nan, "other"

    raw = str(time_control).strip()
    if "+" in raw:
        parts = raw.split("+")
        if len(parts) != 2:
            return np.nan, np.nan, "other"
        try:
            base_sec = float(parts[0])
            inc_sec = float(parts[1])
        except ValueError:
            return np.nan, np.nan, "other"
    elif "/" not in raw and raw not in {"-", "?"}:
        # Plain numeric time control (common in Chess.com exports without "+0").
        try:
            base_sec = float(raw)
        except ValueError:
            return np.nan, np.nan, "other"
        if not np.isfinite(base_sec) or base_sec < 0:
            return np.nan, np.nan, "other"
        inc_sec = 0.0
    else:
        return np.nan, np.nan, "other"

    if not (np.isfinite(base_sec) and np.isfinite(inc_sec)) or base_sec < 0 or inc_sec < 0:
        return np.nan, np.nan, "other"

    # Match Lichess estimated-game-duration buckets (base + 40 * increment).
    est_total = base_sec + 40.0 * inc_sec
    if est_total < 180:
        category = "bullet"
    elif est_total < 480:
        category = "blitz"
    elif est_total < 1500:
        category = "rapid"
    else:
        category = "classical"
    return base_sec, inc_sec, category


def parse_clk_seconds(comments: list[str] | None) -> float:
    """Extract remaining clock time in seconds from a node's ``comments`` list."""
    if not comments:
        return np.nan
    match = _CLK_RE.search(" ".join(comments))
    if not match:
        return np.nan
    hours = float(match.group(1)) if match.group(1) else 0.0
    minutes = float(match.group(2))
    seconds = float(match.group(3))
    return hours * 3600.0 + minutes * 60.0 + seconds


def parse_eval_cp(comments: list[str] | None) -> float:
    """Extract engine evaluation in pawns from ``comments`` (mate scores capped at ±100)."""
    if not comments:
        return np.nan
    match = _EVAL_RE.search(" ".join(comments))
    if not match:
        return np.nan
    raw = match.group(1)
    if raw.startswith("#"):
        # Encode mate-in-N as a large signed value preserving side advantage.
        return -100.0 if raw.startswith("#-") else 100.0
    return float(raw)


def _game_phase(ply: int) -> str:
    """Coarse game-phase bucket based on half-move (ply) index."""
    if ply <= 20:
        return "opening"
    if ply <= 60:
        return "middlegame"
    return "endgame"


def expand_game_to_moves(
    game: chess.pgn.Game,
    idx: int,
    min_moves: int = 6,
    include_eval: bool = False,
    include_move_uci: bool = False,
) -> list[dict]:
    """Expand one complete PGN game into move-level (ply) feature dicts.

    Target column ``is_bot`` is 1 when the side-to-move holds the ``BOT`` title,
    else 0. Title headers, usernames, and post-move outcomes (``Result``,
    ``Termination``) are intentionally excluded to prevent label leakage.
    """
    headers = game.headers
    result = headers.get("Result", "")
    if game.errors or result not in VALID_RESULTS:
        return []

    base_sec, inc_sec, tc_cat = parse_time_control(headers.get("TimeControl"))
    white_elo = pd.to_numeric(headers.get("WhiteElo"), errors="coerce")
    black_elo = pd.to_numeric(headers.get("BlackElo"), errors="coerce")
    white_is_bot = int(headers.get("WhiteTitle") == "BOT")
    black_is_bot = int(headers.get("BlackTitle") == "BOT")

    site = headers.get("Site", "")
    link = headers.get("Link", "")
    if "lichess.org" in site:
        game_id = site.rstrip("/").split("/")[-1]
    elif "chess.com" in link.lower():
        # Chess.com puts the game URL in [Link "..."] while [Site "Chess.com"].
        game_id = f"chesscom_{link.rstrip('/').split('/')[-1]}"
    else:
        game_id = f"game_{idx}"

    # Track each side's previous remaining clock to compute per-move think time.
    prev_clk = {True: base_sec, False: base_sec}
    last_comments: list[str] = []
    rows: list[dict] = []

    ply = 0
    node = game.next()
    while node is not None:
        ply += 1
        # node.turn() is the side *after* the move, so the mover is the opposite color.
        mover_is_white = not node.turn()
        comments = node.comments or []
        if comments:
            last_comments = comments

        clk_sec = parse_clk_seconds(comments)
        p_clk = prev_clk[mover_is_white]
        if np.isfinite(clk_sec) and np.isfinite(p_clk):
            # Think time = previous clock + increment - current clock (clamped at 0).
            inc = inc_sec if np.isfinite(inc_sec) else 0.0
            think_time = max(0.0, p_clk + inc - clk_sec)
            prev_clk[mover_is_white] = clk_sec
        else:
            think_time = np.nan
            # If base_sec was unavailable (e.g., unusual TimeControl header), seed
            # prev_clk from this player's first observed clock timestamp so later
            # moves still yield valid elapsed think times.
            if np.isfinite(clk_sec) and not np.isfinite(p_clk):
                prev_clk[mover_is_white] = clk_sec

        time_ratio = (
            clk_sec / base_sec
            if (np.isfinite(clk_sec) and np.isfinite(base_sec) and base_sec > 0)
            else np.nan
        )
        is_low_time = int(clk_sec < 10.0) if np.isfinite(clk_sec) else 0

        player_elo = float(white_elo) if mover_is_white else float(black_elo)
        opp_elo = float(black_elo) if mover_is_white else float(white_elo)
        elo_diff = (
            player_elo - opp_elo
            if (np.isfinite(player_elo) and np.isfinite(opp_elo))
            else np.nan
        )

        row = {
            "game_id": game_id,
            "ply": ply,
            "is_white": int(mover_is_white),
            "player_elo": player_elo,
            "opponent_elo": opp_elo,
            "elo_diff": elo_diff,
            "base_sec": base_sec,
            "inc_sec": inc_sec,
            "time_control_cat": tc_cat,
            "game_phase": _game_phase(ply),
            "clk_sec": clk_sec,
            "think_time_sec": think_time,
            "time_ratio": time_ratio,
            "is_low_time": is_low_time,
            "is_bot": white_is_bot if mover_is_white else black_is_bot,
        }
        if include_eval:
            row["eval_cp"] = parse_eval_cp(comments)
        if include_move_uci:
            # Record canonical UCI move (e.g., "e2e4") when requested for Maia FEN replay.
            row["move_uci"] = node.move.uci() if node.move is not None else None
        rows.append(row)
        node = node.next()

    # Skip mid-comment truncated games and very short games (e.g., immediate aborts).
    cut_mid_comment = any("\n" in c for c in last_comments)
    if cut_mid_comment or ply < min_moves:
        return []
    return rows


def load_moves_dataset(
    path: Path,
    max_games: int | None = None,
    min_moves: int = 6,
    include_eval: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Stream a .pgn.zst file and return a move-level DataFrame plus loader stats."""
    stream_state: dict[str, str | None] = {"error": None}
    all_rows: list[dict] = []
    games_seen = 0
    games_kept = 0
    last_game_id: str | None = None

    for idx, game in enumerate(stream_pgn_games(path, state=stream_state, max_games=max_games)):
        games_seen += 1
        game_rows = expand_game_to_moves(
            game, idx=idx, min_moves=min_moves, include_eval=include_eval
        )
        if not game_rows:
            continue
        games_kept += 1
        last_game_id = game_rows[0]["game_id"]
        all_rows.extend(game_rows)

    # Drop the final game if decompression errored mid-stream.
    if stream_state["error"] and last_game_id is not None:
        all_rows = [r for r in all_rows if r["game_id"] != last_game_id]
        games_kept -= 1

    moves_df = pd.DataFrame(all_rows)
    stats = {
        "games_seen": games_seen,
        "games_kept": games_kept,
        "total_moves": len(moves_df),
        "truncation_error": stream_state["error"],
    }
    return moves_df, stats


def split_by_game_id(
    df: pd.DataFrame,
    group_col: str = "game_id",
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split move-level rows into train / validation / test sets grouped by ``game_id``.

    Grouping ensures moves from the same game never appear in multiple splits,
    preventing optimistic leakage scores. Always call this BEFORE fitting
    imputers, scalers, encoders, or resampling steps.
    """
    if not (0 < test_size < 1) or not (0 < val_size < 1) or (test_size + val_size >= 1):
        raise ValueError("test_size and val_size must be in (0, 1) and sum to < 1.")

    # Step 1: hold out the test games.
    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(outer.split(df, groups=df[group_col]))
    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Step 2: split the remaining games into train and validation.
    relative_val = val_size / (1.0 - test_size)
    inner = GroupShuffleSplit(n_splits=1, test_size=relative_val, random_state=random_state)
    train_idx, val_idx = next(inner.split(train_val_df, groups=train_val_df[group_col]))
    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

    return train_df, val_df, test_df


def sample_train_games(
    train_df: pd.DataFrame,
    human_to_bot_ratio: float = 10.0,
    target_col: str = "is_bot",
    group_col: str = "game_id",
    random_state: int = 42,
) -> pd.DataFrame:
    """Strategy A training-only downsample: keep all BOT games and sample human games.

    Apply ONLY to the training split after ``split_by_game_id`` so validation and
    test sets preserve the natural class distribution.
    """
    rng = np.random.default_rng(random_state)
    game_has_bot = train_df.groupby(group_col)[target_col].max()
    bot_game_ids = game_has_bot[game_has_bot == 1].index.to_numpy()
    human_game_ids = game_has_bot[game_has_bot == 0].index.to_numpy()

    if len(bot_game_ids) == 0 or len(human_game_ids) == 0:
        return train_df.copy()

    n_human_keep = min(len(human_game_ids), int(round(len(bot_game_ids) * human_to_bot_ratio)))
    sampled_human_ids = rng.choice(human_game_ids, size=n_human_keep, replace=False)
    keep_ids = set(bot_game_ids) | set(sampled_human_ids)
    return train_df[train_df[group_col].isin(keep_ids)].reset_index(drop=True)


def sample_train_games_elo_matched(
    train_df: pd.DataFrame,
    human_to_bot_ratio: float = 10.0,
    elo_bins: Sequence[float] = (0, 1500, 2000, 2500, 4000),
    target_col: str = "is_bot",
    elo_col: str = "player_elo",
    group_col: str = "game_id",
    random_state: int = 42,
) -> pd.DataFrame:
    """Elo-matched training-only downsample to reduce rating-shortcut false positives.

    Unlike ``sample_train_games``, which draws human games uniformly across all
    ratings, this helper bins games by Elo and samples up to
    ``human_to_bot_ratio * n_bot_in_bin`` human games from the *same* Elo band
    (without replacement). If a high-Elo bin has fewer human games than the
    target, all available human games in that bin are kept.

    Game-level Elo is computed as the mean ``elo_col`` of BOT plies for BOT
    games (so we match against the bot's own strength) and the mean ``elo_col``
    across all plies for human-only games.

    Apply ONLY to the training split after ``split_by_game_id`` so validation
    and test sets keep their natural class and Elo distributions.
    """
    if len(elo_bins) < 2:
        raise ValueError("elo_bins must contain at least two bin edges.")

    rng = np.random.default_rng(random_state)

    game_has_bot = train_df.groupby(group_col)[target_col].max()
    bot_game_ids = game_has_bot[game_has_bot == 1].index
    human_game_ids = game_has_bot[game_has_bot == 0].index

    if len(bot_game_ids) == 0 or len(human_game_ids) == 0:
        return train_df.copy()

    # Keep all BOT games intact; bin them by the BOT side's average Elo.
    bot_rows = train_df[train_df[target_col] == 1]
    bot_game_elo = bot_rows.groupby(group_col)[elo_col].mean()
    bot_game_bins = pd.cut(bot_game_elo, bins=elo_bins)

    # Bin human-only games by their average player Elo across both sides.
    human_rows = train_df[train_df[group_col].isin(human_game_ids)]
    human_game_elo = human_rows.groupby(group_col)[elo_col].mean()
    human_game_bins = pd.cut(human_game_elo, bins=elo_bins)

    keep_ids: set = set(bot_game_ids)
    # Match human game count to BOT game count inside each Elo band.
    for elo_bin in bot_game_bins.cat.categories:
        n_bot = int((bot_game_bins == elo_bin).sum())
        if n_bot == 0:
            continue
        eligible_humans = human_game_bins[human_game_bins == elo_bin].index.to_numpy()
        if len(eligible_humans) == 0:
            continue
        n_keep = min(len(eligible_humans), int(round(n_bot * human_to_bot_ratio)))
        sampled_humans = rng.choice(eligible_humans, size=n_keep, replace=False)
        keep_ids.update(sampled_humans)

    return train_df[train_df[group_col].isin(keep_ids)].reset_index(drop=True)
