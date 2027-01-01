"""Two-stage %eval dataset sourcing with explicit selection-bias auditing.

Stage 1:
    Stream the full local ``data/raw/lichess_sample.pgn.zst`` (``max_games=None``,
    no disk decompression) and extract complete games with both ``%eval`` and
    ``%clk`` annotations while recording ``%eval`` coverage for BOT vs. human.

Stage 2 (optional, ``--fetch-api``):
    If validation or test splits still contain fewer than ``--min-bot-per-split``
    (default 50) ``%eval`` BOT games, fetch additional analyzed games from the
    Lichess API for a diverse, randomly sampled set of BOT and Elo-matched human
    usernames with polite rate limiting and ``429`` backoff.

Selection-bias controls:
    - Never mix ``has_eval == False`` games into the output subset.
    - Never impute missing ``%eval`` values (missing move evals remain ``NaN``).
    - Split strictly by ``game_id`` (train / val / test) BEFORE matching.
    - Match human-only games to the BOT pool's ``(elo_band, time_control_cat)``
      distribution inside each split and print a full bias audit report.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import io
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Iterable

import chess.pgn
import numpy as np
import pandas as pd
import requests

# Allow running directly as `python src/fetch_eval_games.py` from repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import VALID_RESULTS, stream_pgn_games  # noqa: E402
from src.preprocessing import (  # noqa: E402
    expand_game_to_moves,
    parse_time_control,
    split_by_game_id,
)

# Canonical rating bands matching README.md evaluation slices.
ELO_BAND_ORDER = ("<1500", "1500-2000", "2000-2500", "2500+", "unknown")
TIME_CONTROL_ORDER = ("bullet", "blitz", "rapid", "classical", "other")

# Columns kept strictly for auditing, provenance, and splitting (not model features).
AUDIT_ONLY_COLUMNS = (
    "game_id",
    "player_username",
    "source",
    "split",
    "is_matched",
    "has_eval",
    "has_clk",
    "is_human_mimic_bot",
)

# Regex matching known human-mimicry BOT accounts (maia*, leela*-humanized).
# Always applied strictly when is_bot == 1 so human usernames containing "maia" are never tagged.
HUMAN_MIMIC_BOT_PATTERN = re.compile(
    r"(?:^maia|maia\d|maia[_-]|levymaia|leela.*human|human.*leela|humanized)",
    re.IGNORECASE,
)


def is_human_mimic_bot_username(username: str | None) -> bool:
    """Return True if a BOT username matches known human-mimicry families."""
    if not username:
        return False
    return bool(HUMAN_MIMIC_BOT_PATTERN.search(str(username).strip()))


def tag_human_mimic_bots(
    df: pd.DataFrame,
    username_col: str = "player_username",
    is_bot_col: str = "is_bot",
) -> pd.Series:
    """Return a boolean Series marking human-mimicry BOT rows (strictly False for humans)."""
    if username_col not in df.columns or is_bot_col not in df.columns:
        return pd.Series(False, index=df.index, dtype=bool)
    is_bot_mask = df[is_bot_col].fillna(0).astype(int) == 1
    mimic_name_mask = df[username_col].fillna("").astype(str).map(is_human_mimic_bot_username)
    return (is_bot_mask & mimic_name_mask).astype(bool)


def assign_elo_band(elo: float | int | None) -> str:
    """Map a numeric Elo rating into the project's canonical rating band."""
    if elo is None or not np.isfinite(float(elo)):
        return "unknown"
    val = float(elo)
    if val < 1500:
        return "<1500"
    if val < 2000:
        return "1500-2000"
    if val < 2500:
        return "2000-2500"
    return "2500+"


def inspect_game_annotations(game: chess.pgn.Game) -> tuple[int, int, int, bool]:
    """Count moves, ``%clk`` tags, ``%eval`` tags, and mid-comment truncation."""
    n_moves = 0
    clk_moves = 0
    eval_moves = 0
    last_comments: list[str] = []

    node = game.next()
    while node is not None:
        n_moves += 1
        if node.comments:
            last_comments = node.comments
            joined = " ".join(node.comments)
            if "%clk" in joined:
                clk_moves += 1
            if "%eval" in joined:
                eval_moves += 1
        node = node.next()

    cut_mid_comment = any("\n" in c for c in last_comments)
    return n_moves, clk_moves, eval_moves, cut_mid_comment


def _game_id_from_headers(headers: chess.pgn.Headers, fallback_idx: int) -> str:
    """Extract the Lichess game ID from the Site header when available."""
    site = headers.get("Site", "")
    return site.rstrip("/").split("/")[-1] if "lichess.org" in site else f"game_{fallback_idx}"


def extract_game_audit_and_moves(
    game: chess.pgn.Game,
    idx: int,
    source: str,
    min_moves: int = 6,
    include_move_uci: bool = False,
) -> tuple[dict | None, list[dict] | None]:
    """Return ``(game_audit_row, eval_move_rows)`` for one complete PGN game.

    ``game_audit_row`` is populated for *every* complete game so we can measure
    ``%eval`` coverage bias between BOT and human games. ``eval_move_rows`` is
    returned ONLY when both ``has_eval`` and ``has_clk`` are True; otherwise it
    is ``None`` so unanalyzed games are never mixed into the ``%eval`` subset.
    """
    headers = game.headers
    result = headers.get("Result", "")
    n_moves, clk_moves, eval_moves, cut_mid_comment = inspect_game_annotations(game)

    if game.errors or result not in VALID_RESULTS or n_moves == 0 or cut_mid_comment:
        return None, None

    game_id = _game_id_from_headers(headers, idx)
    white_user = headers.get("White", "") or ""
    black_user = headers.get("Black", "") or ""
    white_is_bot = int(headers.get("WhiteTitle") == "BOT")
    black_is_bot = int(headers.get("BlackTitle") == "BOT")
    white_is_mimic_bot = bool(white_is_bot == 1 and is_human_mimic_bot_username(white_user))
    black_is_mimic_bot = bool(black_is_bot == 1 and is_human_mimic_bot_username(black_user))
    has_bot = int(white_is_bot or black_is_bot)

    white_elo = pd.to_numeric(headers.get("WhiteElo"), errors="coerce")
    black_elo = pd.to_numeric(headers.get("BlackElo"), errors="coerce")
    _, _, tc_cat = parse_time_control(headers.get("TimeControl"))

    # Use the BOT side's Elo for BOT games so coverage/balance reflects bot strength.
    if white_is_bot and not black_is_bot:
        rep_elo = float(white_elo) if np.isfinite(white_elo) else np.nan
    elif black_is_bot and not white_is_bot:
        rep_elo = float(black_elo) if np.isfinite(black_elo) else np.nan
    else:
        vals = [float(v) for v in (white_elo, black_elo) if np.isfinite(v)]
        rep_elo = float(np.mean(vals)) if vals else np.nan

    has_clk = clk_moves > 0
    has_eval = eval_moves > 0

    audit_row = {
        "game_id": game_id,
        "source": source,
        "has_bot": has_bot,
        "white_is_bot": white_is_bot,
        "black_is_bot": black_is_bot,
        "white_is_mimic_bot": white_is_mimic_bot,
        "black_is_mimic_bot": black_is_mimic_bot,
        "white_user": white_user,
        "black_user": black_user,
        "white_elo": float(white_elo) if np.isfinite(white_elo) else np.nan,
        "black_elo": float(black_elo) if np.isfinite(black_elo) else np.nan,
        "rep_elo": rep_elo,
        "elo_band": assign_elo_band(rep_elo),
        "time_control_cat": tc_cat,
        "n_moves": n_moves,
        "clk_moves": clk_moves,
        "eval_moves": eval_moves,
        "has_clk": has_clk,
        "has_eval": has_eval,
        "kept_in_eval_subset": False,
    }

    # Strictly exclude games missing either %eval or %clk, or shorter than min_moves.
    if not (has_eval and has_clk and n_moves >= min_moves):
        return audit_row, None

    # Reuse the project's canonical move-level extractor so timing math stays identical.
    move_rows = expand_game_to_moves(
        game,
        idx=idx,
        min_moves=min_moves,
        include_eval=True,
        include_move_uci=include_move_uci,
    )
    if not move_rows:
        return audit_row, None

    audit_row["kept_in_eval_subset"] = True
    for row in move_rows:
        # Store username and mimicry tag strictly for auditing/slicing (never model features).
        row["player_username"] = white_user if row["is_white"] == 1 else black_user
        row["is_human_mimic_bot"] = bool(
            row["is_bot"] == 1 and is_human_mimic_bot_username(row["player_username"])
        )
        row["elo_band"] = assign_elo_band(row["player_elo"])
        row["source"] = source
        row["has_eval"] = True
        row["has_clk"] = True

    return audit_row, move_rows


def _collect_candidate_users(
    audit_df: pd.DataFrame,
) -> tuple[set[str], dict[str, set[str]]]:
    """Collect unique BOT usernames and Elo-banded human usernames for Stage 2."""
    bot_users: set[str] = set()
    human_by_band: dict[str, set[str]] = defaultdict(set)

    for row in audit_df.itertuples(index=False):
        if row.white_is_bot and row.white_user:
            bot_users.add(row.white_user)
        elif not row.white_is_bot and row.white_user:
            human_by_band[assign_elo_band(row.white_elo)].add(row.white_user)

        if row.black_is_bot and row.black_user:
            bot_users.add(row.black_user)
        elif not row.black_is_bot and row.black_user:
            human_by_band[assign_elo_band(row.black_elo)].add(row.black_user)

    # Remove any username that appears as a BOT from the human candidate pool.
    for band in list(human_by_band):
        human_by_band[band] -= bot_users

    return bot_users, human_by_band


def stream_local_eval_games(
    pgn_path: Path,
    max_games: int | None = None,
    min_moves: int = 6,
    include_move_uci: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Stage 1: stream a local ``.pgn.zst`` file with no disk decompression."""
    stream_state: dict[str, str | None] = {"error": None}
    audit_rows: list[dict] = []
    eval_move_rows: list[dict] = []
    seen_game_ids: set[str] = set()
    games_seen = 0
    duplicates_skipped = 0
    last_game_id: str | None = None

    for idx, game in enumerate(stream_pgn_games(pgn_path, state=stream_state, max_games=max_games)):
        games_seen += 1
        audit_row, move_rows = extract_game_audit_and_moves(
            game,
            idx=idx,
            source="local_pgn_zst",
            min_moves=min_moves,
            include_move_uci=include_move_uci,
        )
        if audit_row is None:
            continue

        gid = audit_row["game_id"]
        if gid in seen_game_ids:
            duplicates_skipped += 1
            continue
        seen_game_ids.add(gid)
        audit_rows.append(audit_row)
        last_game_id = gid

        if move_rows:
            eval_move_rows.extend(move_rows)

    # If decompression errored mid-stream, drop the final parsed game as a precaution.
    if stream_state["error"] and last_game_id is not None:
        audit_rows = [r for r in audit_rows if r["game_id"] != last_game_id]
        eval_move_rows = [r for r in eval_move_rows if r["game_id"] != last_game_id]

    stats = {
        "games_seen": games_seen,
        "complete_games": len(audit_rows),
        "duplicates_skipped": duplicates_skipped,
        "eval_clk_games": len({r["game_id"] for r in eval_move_rows}),
        "truncation_error": stream_state["error"],
    }
    return pd.DataFrame(eval_move_rows), pd.DataFrame(audit_rows), stats


def _request_with_backoff(
    session: requests.Session,
    url: str,
    params: dict | None = None,
    headers: dict | None = None,
    timeout_sec: float = 30.0,
    max_retries: int = 3,
) -> requests.Response | None:
    """Perform a GET request with exponential backoff on HTTP 429 rate limits."""
    for attempt in range(max_retries + 1):
        try:
            resp = session.get(url, params=params, headers=headers, timeout=timeout_sec)
        except requests.RequestException as exc:
            if attempt == max_retries:
                print(f"  [api warning] {url} failed after {attempt + 1} tries: {exc}")
                return None
            time.sleep(2.0 ** attempt)
            continue

        if resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After")
            wait_sec = float(retry_after) if (retry_after and retry_after.isdigit()) else max(60.0, 2.0 ** (attempt + 2))
            if attempt == max_retries:
                print(f"  [api warning] 429 rate limit persists for {url}; skipping.")
                return None
            print(f"  [api] HTTP 429 received; sleeping {wait_sec:.1f}s before retry...")
            time.sleep(wait_sec)
            continue

        if resp.status_code != 200:
            print(f"  [api warning] {url} returned HTTP {resp.status_code}; skipping.")
            return None
        return resp

    return None


def fetch_online_bots_with_ratings(
    limit: int = 120,
    timeout_sec: float = 15.0,
    session: requests.Session | None = None,
) -> list[dict]:
    """Discover online BOT accounts with representative Elo, band, and mimicry flag."""
    sess = session or requests.Session()
    headers = {"Accept": "application/x-ndjson", "User-Agent": "chess-ml-v25-eval-fetcher"}
    resp = _request_with_backoff(
        sess,
        "https://lichess.org/api/bot/online",
        params={"nb": limit},
        headers=headers,
        timeout_sec=timeout_sec,
        max_retries=2,
    )
    if resp is None:
        return []

    bots: list[dict] = []
    for line in resp.text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        username = obj.get("username")
        if not username:
            continue
        perfs = obj.get("perfs") or {}
        # Prefer blitz/rapid ratings (most common in eval_subset), then bullet/classical.
        rep_elo = np.nan
        for tc_key in ("blitz", "rapid", "bullet", "classical"):
            rating = (perfs.get(tc_key) or {}).get("rating")
            if rating is not None and np.isfinite(float(rating)):
                rep_elo = float(rating)
                break
        bots.append(
            {
                "username": username,
                "rep_elo": rep_elo,
                "elo_band": assign_elo_band(rep_elo),
                "is_human_mimic_bot": is_human_mimic_bot_username(username),
            }
        )
    return bots


def fetch_online_bot_usernames(
    limit: int = 40,
    timeout_sec: float = 15.0,
    session: requests.Session | None = None,
) -> list[str]:
    """Discover additional online BOT accounts via Lichess public endpoint."""
    bots = fetch_online_bots_with_ratings(limit=limit, timeout_sec=timeout_sec, session=session)
    return [b["username"] for b in bots]


def fetch_lichess_user_games(
    username: str,
    max_games: int = 20,
    delay_sec: float = 1.5,
    timeout_sec: float = 30.0,
    max_retries: int = 3,
    token: str | None = None,
    session: requests.Session | None = None,
) -> list[chess.pgn.Game]:
    """Fetch analyzed games (with ``%eval`` and ``%clk``) for one Lichess user."""
    sess = session or requests.Session()
    headers = {
        "Accept": "application/x-chess-pgn",
        "User-Agent": "chess-ml-v2-eval-fetcher",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    params = {
        "max": max_games,
        "rated": "true",
        "analysed": "true",
        "evals": "true",
        "clocks": "true",
        "pgnInJson": "false",
        "perfType": "bullet,blitz,rapid,classical",
    }
    url = f"https://lichess.org/api/games/user/{username}"
    resp = _request_with_backoff(
        sess,
        url,
        params=params,
        headers=headers,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
    )
    if delay_sec > 0:
        time.sleep(delay_sec)
    if resp is None or not resp.text.strip():
        return []

    games: list[chess.pgn.Game] = []
    text_io = io.StringIO(resp.text)
    while True:
        game = chess.pgn.read_game(text_io)
        if game is None:
            break
        games.append(game)
    return games


def _count_eval_bot_games_by_split(
    eval_moves_df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, int]:
    """Quickly count unique BOT games per split to decide if Stage 2 is needed."""
    if eval_moves_df.empty:
        return {"train": 0, "val": 0, "test": 0}
    n_games = eval_moves_df["game_id"].nunique()
    if n_games < 5:
        n_bot = int((eval_moves_df.groupby("game_id")["is_bot"].max() == 1).sum())
        return {"train": n_bot, "val": 0, "test": 0}

    train_df, val_df, test_df = split_by_game_id(
        eval_moves_df,
        group_col="game_id",
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
    )
    counts = {}
    for name, part in (("train", train_df), ("val", val_df), ("test", test_df)):
        counts[name] = int((part.groupby("game_id")["is_bot"].max() == 1).sum()) if not part.empty else 0
    return counts


def fetch_api_backfill(
    existing_game_ids: set[str],
    bot_candidates: Iterable[str],
    human_candidates_by_band: dict[str, set[str]],
    bot_band_weights: dict[str, float],
    n_bot_users: int = 20,
    n_human_users: int = 25,
    max_games_per_user: int = 15,
    delay_sec: float = 1.5,
    min_moves: int = 6,
    random_state: int = 42,
    token: str | None = None,
    discover_online_bots: bool = True,
    include_move_uci: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Stage 2: fetch diverse, rate-limit-safe analyzed BOT and human games."""
    rng = random.Random(random_state)
    session = requests.Session()

    bot_pool = sorted(set(bot_candidates))
    if discover_online_bots and len(bot_pool) < n_bot_users:
        print(f"  [api] Local BOT pool has {len(bot_pool)} accounts; discovering more online...")
        online_bots = fetch_online_bot_usernames(limit=max(40, n_bot_users * 2), session=session)
        bot_pool = sorted(set(bot_pool) | set(online_bots))

    rng.shuffle(bot_pool)
    selected_bots = bot_pool[:n_bot_users]

    # Sample human usernames proportionally to the BOT pool's Elo-band distribution.
    selected_humans: list[str] = []
    used_humans: set[str] = set()
    bands_with_weights = [(b, w) for b, w in bot_band_weights.items() if w > 0 and human_candidates_by_band.get(b)]
    if bands_with_weights:
        total_w = sum(w for _, w in bands_with_weights)
        for band, weight in bands_with_weights:
            target_n = max(1, int(round(n_human_users * (weight / total_w))))
            pool = sorted(human_candidates_by_band[band] - used_humans)
            rng.shuffle(pool)
            pick = pool[:target_n]
            selected_humans.extend(pick)
            used_humans.update(pick)
    else:
        all_humans = sorted(set().union(*human_candidates_by_band.values())) if human_candidates_by_band else []
        rng.shuffle(all_humans)
        selected_humans = all_humans[:n_human_users]

    audit_rows: list[dict] = []
    move_rows_all: list[dict] = []
    seen_ids = set(existing_game_ids)
    api_idx = 0
    fetched_bot_users = 0
    fetched_human_users = 0

    for label, users in (("BOT", selected_bots), ("human", selected_humans)):
        print(f"  [api] Fetching up to {max_games_per_user} analyzed games for {len(users)} {label} accounts...")
        for user in users:
            games = fetch_lichess_user_games(
                user,
                max_games=max_games_per_user,
                delay_sec=delay_sec,
                token=token,
                session=session,
            )
            if not games:
                continue
            if label == "BOT":
                fetched_bot_users += 1
            else:
                fetched_human_users += 1

            for game in games:
                api_idx += 1
                audit_row, move_rows = extract_game_audit_and_moves(
                    game,
                    idx=10_000_000 + api_idx,
                    source="lichess_api",
                    min_moves=min_moves,
                    include_move_uci=include_move_uci,
                )
                if audit_row is None:
                    continue
                gid = audit_row["game_id"]
                if gid in seen_ids:
                    continue
                seen_ids.add(gid)
                audit_rows.append(audit_row)
                if move_rows:
                    move_rows_all.extend(move_rows)

    api_stats = {
        "bot_users_targeted": len(selected_bots),
        "bot_users_fetched": fetched_bot_users,
        "human_users_targeted": len(selected_humans),
        "human_users_fetched": fetched_human_users,
        "complete_games": len(audit_rows),
        "eval_clk_games": len({r["game_id"] for r in move_rows_all}),
    }
    return pd.DataFrame(move_rows_all), pd.DataFrame(audit_rows), api_stats


def fetch_api_backfill_v25(
    existing_game_ids: set[str],
    local_audit_df: pd.DataFrame,
    human_candidates_by_band: dict[str, set[str]],
    n_low_elo_bot_users: int = 40,
    n_human_users: int = 80,
    max_games_per_bot: int = 15,
    max_games_per_human: int = 10,
    max_mimic_bots: int = 4,
    delay_sec: float = 1.5,
    min_moves: int = 6,
    random_state: int = 42,
    token: str | None = None,
    discover_online_bots: bool = True,
    include_move_uci: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """v2.5 balanced Stage 2 backfill targeting source-confound cleanup.

    1. Prioritizes diverse <2000 BOT accounts (`<1500` and `1500-2000`) while capping
       human-mimicry bots (maia*, leela*-humanized) at ``max_mimic_bots``.
    2. Samples Elo-matched ``lichess_api`` humans strictly proportional to the
       ``local_pgn_zst`` human Elo-band distribution so Probe B ROC-AUC drops
       toward ~0.50 (pure source should not separate humans).
    3. Records ``move_uci`` symmetrically across sources when ``include_move_uci=True``.
    """
    rng = random.Random(random_state)
    session = requests.Session()

    # Build local BOT rating map as fallback/seed alongside live online discovery.
    local_bot_info: dict[str, dict] = {}
    if not local_audit_df.empty:
        for row in local_audit_df.itertuples(index=False):
            if row.white_is_bot and row.white_user:
                local_bot_info[row.white_user] = {
                    "username": row.white_user,
                    "rep_elo": row.white_elo,
                    "elo_band": assign_elo_band(row.white_elo),
                    "is_human_mimic_bot": is_human_mimic_bot_username(row.white_user),
                }
            if row.black_is_bot and row.black_user:
                local_bot_info[row.black_user] = {
                    "username": row.black_user,
                    "rep_elo": row.black_elo,
                    "elo_band": assign_elo_band(row.black_elo),
                    "is_human_mimic_bot": is_human_mimic_bot_username(row.black_user),
                }

    if discover_online_bots:
        print("  [api v2.5] Discovering online BOTs with ratings to target <2000 accounts...")
        for info in fetch_online_bots_with_ratings(limit=max(120, n_low_elo_bot_users * 4), session=session):
            local_bot_info.setdefault(info["username"], info)

    # Prioritize <2000 non-mimic BOTs first, then capped mimic bots, then remaining bands.
    low_non_mimic = [
        b["username"]
        for b in local_bot_info.values()
        if b["elo_band"] in {"<1500", "1500-2000"} and not b["is_human_mimic_bot"]
    ]
    low_mimic = [
        b["username"]
        for b in local_bot_info.values()
        if b["elo_band"] in {"<1500", "1500-2000"} and b["is_human_mimic_bot"]
    ]
    other_non_mimic = [
        b["username"]
        for b in local_bot_info.values()
        if b["elo_band"] not in {"<1500", "1500-2000"} and not b["is_human_mimic_bot"]
    ]
    rng.shuffle(low_non_mimic)
    rng.shuffle(low_mimic)
    rng.shuffle(other_non_mimic)

    selected_bots = (low_non_mimic + low_mimic[:max_mimic_bots])[:n_low_elo_bot_users]
    if len(selected_bots) < n_low_elo_bot_users:
        need = n_low_elo_bot_users - len(selected_bots)
        selected_bots.extend(other_non_mimic[:need])

    # Match lichess_api human Elo distribution to local_pgn_zst human-only games.
    local_human_bands: Counter[str] = Counter()
    if not local_audit_df.empty:
        hum_audit = local_audit_df[local_audit_df["has_bot"] == 0]
        for row in hum_audit.itertuples(index=False):
            local_human_bands[assign_elo_band(row.white_elo)] += 1
            local_human_bands[assign_elo_band(row.black_elo)] += 1

    # Drop 'unknown' when allocating matched quotas across the 4 canonical Elo bands.
    target_bands = [b for b in ("<1500", "1500-2000", "2000-2500", "2500+") if human_candidates_by_band.get(b)]
    total_local_h = sum(local_human_bands.get(b, 0) for b in target_bands)
    selected_humans: list[str] = []
    used_humans: set[str] = set()
    if target_bands and total_local_h > 0:
        for band in target_bands:
            weight = local_human_bands.get(band, 0) / total_local_h
            target_n = max(1, int(round(n_human_users * weight)))
            pool = sorted(human_candidates_by_band[band] - used_humans)
            rng.shuffle(pool)
            pick = pool[:target_n]
            selected_humans.extend(pick)
            used_humans.update(pick)
    elif target_bands:
        per_band = max(1, n_human_users // len(target_bands))
        for band in target_bands:
            pool = sorted(human_candidates_by_band[band] - used_humans)
            rng.shuffle(pool)
            pick = pool[:per_band]
            selected_humans.extend(pick)
            used_humans.update(pick)

    audit_rows: list[dict] = []
    move_rows_all: list[dict] = []
    seen_ids = set(existing_game_ids)
    api_idx = 0
    fetched_bot_users = 0
    fetched_human_users = 0

    for label, users, cap in (
        ("BOT (<2000 priority)", selected_bots, max_games_per_bot),
        ("human (local-Elo-matched)", selected_humans, max_games_per_human),
    ):
        print(f"  [api v2.5] Fetching up to {cap} analyzed games for {len(users)} {label} accounts...")
        for user in users:
            games = fetch_lichess_user_games(
                user,
                max_games=cap,
                delay_sec=delay_sec,
                token=token,
                session=session,
            )
            if not games:
                continue
            if label.startswith("BOT"):
                fetched_bot_users += 1
            else:
                fetched_human_users += 1

            for game in games:
                api_idx += 1
                audit_row, move_rows = extract_game_audit_and_moves(
                    game,
                    idx=20_000_000 + api_idx,
                    source="lichess_api",
                    min_moves=min_moves,
                    include_move_uci=include_move_uci,
                )
                if audit_row is None:
                    continue
                gid = audit_row["game_id"]
                if gid in seen_ids:
                    continue
                seen_ids.add(gid)
                audit_rows.append(audit_row)
                if move_rows:
                    move_rows_all.extend(move_rows)

    api_stats = {
        "mode": "balance_v25",
        "bot_users_targeted": len(selected_bots),
        "bot_users_fetched": fetched_bot_users,
        "human_users_targeted": len(selected_humans),
        "human_users_fetched": fetched_human_users,
        "complete_games": len(audit_rows),
        "eval_clk_games": len({r["game_id"] for r in move_rows_all}),
    }
    return pd.DataFrame(move_rows_all), pd.DataFrame(audit_rows), api_stats


def _summarize_player_games(moves_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse move-level rows to one row per player-game ``(game_id, is_white)``."""
    if moves_df.empty:
        return pd.DataFrame()
    return (
        moves_df.groupby(["game_id", "is_white"], as_index=False)
        .agg(
            is_bot=("is_bot", "max"),
            player_elo=("player_elo", "first"),
            elo_band=("elo_band", "first"),
            time_control_cat=("time_control_cat", "first"),
            player_username=("player_username", "first"),
            source=("source", "first"),
            split=("split", "first") if "split" in moves_df.columns else ("game_id", lambda _: "unsplit"),
            n_moves=("ply", "count"),
            n_null_eval=("eval_cp", lambda s: int(s.isna().sum())),
        )
    )


def match_human_to_bot_distribution(
    split_df: pd.DataFrame,
    human_to_bot_ratio: float = 10.0,
    random_state: int = 42,
) -> pd.DataFrame:
    """Match human-only games to BOT player-games by ``(elo_band, time_control_cat)``.

    Operates strictly inside a single split (train, val, or test) and always
    selects whole games so ``game_id`` grouping is preserved without leakage.
    Adds boolean column ``is_matched`` instead of silently discarding unmatched rows.
    """
    out = split_df.copy()
    if out.empty:
        out["is_matched"] = pd.Series(dtype=bool)
        return out

    rng = np.random.default_rng(random_state)
    game_has_bot = out.groupby("game_id")["is_bot"].max()
    bot_game_ids = set(game_has_bot[game_has_bot == 1].index)
    human_game_ids = set(game_has_bot[game_has_bot == 0].index)

    if not bot_game_ids or not human_game_ids:
        out["is_matched"] = out["game_id"].isin(bot_game_ids)
        return out

    pg = _summarize_player_games(out)
    bot_pg = pg[pg["is_bot"] == 1]
    # Use human-only games so we never accidentally duplicate or re-select a BOT game.
    human_only_pg = pg[pg["game_id"].isin(human_game_ids)]

    bot_cell_counts = bot_pg.groupby(["elo_band", "time_control_cat"]).size()
    kept_human_game_ids: set[str] = set()

    for (band, tc), n_bot_pg in bot_cell_counts.items():
        # Each human-only game contributes 2 player-games, so divide target by 2.
        target_games = max(1, int(round((n_bot_pg * human_to_bot_ratio) / 2.0)))
        eligible_games = (
            human_only_pg[
                (human_only_pg["elo_band"] == band)
                & (human_only_pg["time_control_cat"] == tc)
                & (~human_only_pg["game_id"].isin(kept_human_game_ids))
            ]["game_id"]
            .unique()
        )
        if len(eligible_games) == 0:
            continue
        n_pick = min(len(eligible_games), target_games)
        chosen = rng.choice(eligible_games, size=n_pick, replace=False)
        kept_human_game_ids.update(chosen.tolist())

    keep_ids = bot_game_ids | kept_human_game_ids
    out["is_matched"] = out["game_id"].isin(keep_ids)
    return out


def split_and_match_eval_dataset(
    eval_moves_df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.2,
    human_to_bot_ratio: float = 10.0,
    random_state: int = 42,
) -> pd.DataFrame:
    """Split strictly by ``game_id`` FIRST, then match within each split."""
    if eval_moves_df.empty:
        return eval_moves_df.copy()

    # Never allow missing-eval-flag games into this dataset.
    if not eval_moves_df["has_eval"].all():
        raise ValueError("eval_moves_df contains rows with has_eval == False.")

    train_df, val_df, test_df = split_by_game_id(
        eval_moves_df,
        group_col="game_id",
        test_size=test_size,
        val_size=val_size,
        random_state=random_state,
    )

    parts: list[pd.DataFrame] = []
    for offset, (split_name, part) in enumerate(
        (("train", train_df), ("val", val_df), ("test", test_df))
    ):
        part = part.copy()
        part["split"] = split_name
        part = match_human_to_bot_distribution(
            part,
            human_to_bot_ratio=human_to_bot_ratio,
            random_state=random_state + offset,
        )
        parts.append(part)

    combined = pd.concat(parts, ignore_index=True)
    return combined


def _format_distribution_table(
    before_pg: pd.DataFrame,
    after_pg: pd.DataFrame,
    col: str,
    categories: tuple[str, ...],
) -> list[str]:
    """Build lines comparing BOT vs. human % share before and after matching."""
    lines = [
        f"  {'Category':<12} | {'BOT (all)':>10} | {'Human (pre)':>11} | {'Human (post)':>12} | {'Post Ratio':>10}",
        "  " + "-" * 67,
    ]

    bot_counts = before_pg[before_pg["is_bot"] == 1][col].value_counts()
    hum_pre = before_pg[before_pg["is_bot"] == 0][col].value_counts()
    hum_post = after_pg[after_pg["is_bot"] == 0][col].value_counts()

    bot_tot = max(1, int(bot_counts.sum()))
    pre_tot = max(1, int(hum_pre.sum()))
    post_tot = max(1, int(hum_post.sum()))

    for cat in categories:
        b = int(bot_counts.get(cat, 0))
        hp = int(hum_pre.get(cat, 0))
        ha = int(hum_post.get(cat, 0))
        if b == 0 and hp == 0 and ha == 0:
            continue
        b_pct = 100.0 * b / bot_tot
        hp_pct = 100.0 * hp / pre_tot
        ha_pct = 100.0 * ha / post_tot
        ratio_str = f"{ha / b:.1f}x" if b > 0 else "n/a"
        lines.append(
            f"  {cat:<12} | {b:>4} ({b_pct:>4.1f}%) | {hp:>5} ({hp_pct:>4.1f}%) | {ha:>6} ({ha_pct:>4.1f}%) | {ratio_str:>10}"
        )
    return lines


def build_bias_audit_report(
    audit_games_df: pd.DataFrame,
    eval_split_df: pd.DataFrame,
    min_bot_per_split: int = 50,
    loader_stats: dict | None = None,
    api_stats: dict | None = None,
) -> str:
    """Format a human-readable selection-bias audit report for stdout."""
    lines: list[str] = ["", "=" * 78, "EVAL DATASET SELECTION-BIAS AUDIT REPORT", "=" * 78]

    if loader_stats:
        lines.append(
            f"Stage 1 local stream: seen={loader_stats['games_seen']:,}, "
            f"complete={loader_stats['complete_games']:,}, "
            f"eval+clk={loader_stats['eval_clk_games']:,}, "
            f"dups_skipped={loader_stats['duplicates_skipped']:,}"
        )
        if loader_stats.get("truncation_error"):
            lines.append(f"  NOTE: truncation detected: {loader_stats['truncation_error']}")
    if api_stats:
        lines.append(
            f"Stage 2 Lichess API: bot_users={api_stats['bot_users_fetched']}/{api_stats['bot_users_targeted']}, "
            f"human_users={api_stats['human_users_fetched']}/{api_stats['human_users_targeted']}, "
            f"eval+clk={api_stats['eval_clk_games']:,}"
        )

    # (a) %eval coverage rate for BOT vs. human games
    lines.extend(["", "(a) %eval Coverage Rate (Complete Games by Class)", "-" * 78])
    lines.append(f"  {'Group':<16} | {'Total':>8} | {'Has %clk':>8} | {'Has %eval':>9} | {'Kept (e+c)':>10} | {'%eval Rate':>10}")
    lines.append("  " + "-" * 74)
    for label, mask in (
        ("BOT games", audit_games_df["has_bot"] == 1),
        ("Human-only", audit_games_df["has_bot"] == 0),
        ("ALL games", pd.Series(True, index=audit_games_df.index)),
    ):
        sub = audit_games_df[mask]
        tot = len(sub)
        n_clk = int(sub["has_clk"].sum()) if tot else 0
        n_eval = int(sub["has_eval"].sum()) if tot else 0
        n_kept = int(sub["kept_in_eval_subset"].sum()) if tot else 0
        pct = 100.0 * n_eval / tot if tot else 0.0
        lines.append(f"  {label:<16} | {tot:>8,} | {n_clk:>8,} | {n_eval:>9,} | {n_kept:>10,} | {pct:>9.2f}%")

    if "source" in audit_games_df.columns and audit_games_df["source"].nunique() > 1:
        lines.append("  Source breakdown (kept eval+clk games):")
        for src, cnt in audit_games_df[audit_games_df["kept_in_eval_subset"]]["source"].value_counts().items():
            lines.append(f"    - {src}: {cnt:,} games")

    if eval_split_df.empty:
        lines.append("\nNo games qualified for the %eval + %clk subset.")
        return "\n".join(lines)

    before_pg = _summarize_player_games(eval_split_df)
    after_df = eval_split_df[eval_split_df["is_matched"]].copy()
    after_pg = _summarize_player_games(after_df)

    # (b) Elo-band and time-control balance before and after matching
    lines.extend(["", "(b) Elo-Band Balance (Player-Games Before vs. After Matching)", "-" * 78])
    lines.extend(_format_distribution_table(before_pg, after_pg, "elo_band", ELO_BAND_ORDER))

    lines.extend(["", "(b) Time-Control Balance (Player-Games Before vs. After Matching)", "-" * 78])
    lines.extend(_format_distribution_table(before_pg, after_pg, "time_control_cat", TIME_CONTROL_ORDER))

    # (c) Unique username counts & concentration
    lines.extend(["", "(c) Unique Username Counts & BOT Concentration (Matched Subset)", "-" * 78])
    lines.append(f"  {'Split':<8} | {'Games':>6} | {'BOT Games':>9} | {'Uniq BOT':>8} | {'Uniq Hum':>8} | {'Top BOT Share':>13} | {'Null %eval':>10}")
    lines.append("  " + "-" * 74)

    val_test_shortfall = False
    for split_name in ("train", "val", "test", "ALL"):
        sub_df = after_df if split_name == "ALL" else after_df[after_df["split"] == split_name]
        sub_pg = after_pg if split_name == "ALL" else after_pg[after_pg["split"] == split_name]
        if sub_df.empty:
            lines.append(f"  {split_name:<8} | {0:>6} | {0:>9} | {0:>8} | {0:>8} | {'n/a':>13} | {'n/a':>10}")
            if split_name in ("val", "test"):
                val_test_shortfall = True
            continue

        n_games = int(sub_df["game_id"].nunique())
        n_bot_games = int((sub_df.groupby("game_id")["is_bot"].max() == 1).sum())
        bot_pg = sub_pg[sub_pg["is_bot"] == 1]
        hum_pg = sub_pg[sub_pg["is_bot"] == 0]
        uniq_bot = int(bot_pg["player_username"].nunique())
        uniq_hum = int(hum_pg["player_username"].nunique())
        null_rate = 100.0 * float(sub_df["eval_cp"].isna().mean())

        if not bot_pg.empty:
            vc = bot_pg["player_username"].value_counts()
            top_share = f"{100.0 * vc.iloc[0] / len(bot_pg):.1f}%"
        else:
            top_share = "n/a"

        lines.append(
            f"  {split_name:<8} | {n_games:>6,} | {n_bot_games:>9,} | {uniq_bot:>8,} | {uniq_hum:>8,} | {top_share:>13} | {null_rate:>9.2f}%"
        )
        if split_name in ("val", "test") and n_bot_games < min_bot_per_split:
            val_test_shortfall = True

    top_bots = after_pg[after_pg["is_bot"] == 1]["player_username"].value_counts().head(5)
    if not top_bots.empty:
        lines.append("  Top 5 BOT usernames (matched player-games): " + ", ".join(f"{u}={c}" for u, c in top_bots.items()))

    # (d) Source Balance & Human-Mimicry BOT Audit (v2.5)
    lines.extend(["", "(d) Source Balance & Human-Mimicry BOT Audit (Matched Player-Games)", "-" * 78])
    for src in ("local_pgn_zst", "lichess_api"):
        s_pg = after_pg[after_pg["source"] == src]
        if s_pg.empty:
            continue
        n_b = int((s_pg["is_bot"] == 1).sum())
        n_h = int((s_pg["is_bot"] == 0).sum())
        lines.append(f"  source={src:<14} | BOT_pg={n_b:>4} | human_pg={n_h:>5}")

    mimic_series = tag_human_mimic_bots(after_pg)
    n_mimic_pg = int(mimic_series.sum())
    mimic_users = sorted(after_pg.loc[mimic_series, "player_username"].unique())
    lines.append(
        f"  is_human_mimic_bot=True: {n_mimic_pg} BOT player-games across {len(mimic_users)} account(s)"
        + (f" ({', '.join(mimic_users[:10])})" if mimic_users else "")
    )

    lines.append("")
    if val_test_shortfall:
        lines.append(
            f"  STATUS: BELOW TARGET (< {min_bot_per_split} %eval BOT games in val and/or test). "
            "Re-run with --fetch-api to backfill diverse analyzed games."
        )
    else:
        lines.append(f"  STATUS: OK (>= {min_bot_per_split} %eval BOT games in both val and test).")

    lines.append("=" * 78)
    return "\n".join(lines)


def save_eval_subset(df: pd.DataFrame, output_path: Path) -> None:
    """Save the matched %eval move-level subset as Parquet."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(output_path, index=False)
    except ImportError as exc:
        raise RuntimeError(
            "Saving Parquet requires 'pyarrow' or 'fastparquet'. "
            "Install one (e.g., `pip install pyarrow`) and add it to requirements.txt."
        ) from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for two-stage %eval sourcing."""
    parser = argparse.ArgumentParser(
        description="Build a selection-bias-audited %eval subset from local PGN.zst (+ optional Lichess API backfill)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=REPO_ROOT / "data" / "raw" / "lichess_sample.pgn.zst",
        help="Path to read-only local .pgn.zst archive.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "eval_subset.parquet",
        help="Output Parquet path for the matched %eval subset.",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=None,
        help="Optional cap on local games to stream (default: None = full file).",
    )
    parser.add_argument(
        "--min-moves",
        type=int,
        default=6,
        help="Minimum plies required to keep a complete game.",
    )
    parser.add_argument(
        "--min-bot-per-split",
        type=int,
        default=50,
        help="Target minimum %eval BOT games in val and test splits.",
    )
    parser.add_argument(
        "--human-to-bot-ratio",
        type=float,
        default=10.0,
        help="Max matched human:BOT player-game ratio per (elo_band, time_control_cat) cell.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of games held out for test split (grouped by game_id).",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=0.2,
        help="Fraction of games held out for validation split (grouped by game_id).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for splitting, matching, and API sampling.",
    )
    parser.add_argument(
        "--fetch-api",
        action="store_true",
        help="Enable Stage 2 Lichess API backfill if val/test BOT count < --min-bot-per-split.",
    )
    parser.add_argument(
        "--force-api",
        action="store_true",
        help="Force Stage 2 API backfill even if local dump meets --min-bot-per-split.",
    )
    parser.add_argument(
        "--api-bot-users",
        type=int,
        default=20,
        help="Number of diverse BOT usernames to sample for Stage 2 API fetch.",
    )
    parser.add_argument(
        "--api-human-users",
        type=int,
        default=25,
        help="Number of Elo-matched human usernames to sample for Stage 2 API fetch.",
    )
    parser.add_argument(
        "--api-max-games-per-user",
        type=int,
        default=15,
        help="Cap games fetched per account to prevent a single bot dominating.",
    )
    parser.add_argument(
        "--api-delay-sec",
        type=float,
        default=1.5,
        help="Polite sleep delay (seconds) between Lichess API requests.",
    )
    parser.add_argument(
        "--no-discover-online-bots",
        action="store_true",
        help="Do not query /api/bot/online when local BOT username pool is small.",
    )
    parser.add_argument(
        "--keep-unmatched",
        action="store_true",
        help="Save all has_eval+has_clk rows with an `is_matched` flag instead of filtering to matched only.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run streaming and print the bias audit report without writing the Parquet output.",
    )
    parser.add_argument(
        "--balance-v25",
        action="store_true",
        help=(
            "v2.5 source-confound cleanup mode: pull diverse <2000 BOTs (capping human-mimicry bots) "
            "and local-Elo-matched lichess_api humans to drive Probe B ROC-AUC toward ~0.50, "
            "and record move_uci symmetrically for Maia scoring."
        ),
    )
    parser.add_argument(
        "--v25-low-elo-bot-users",
        type=int,
        default=40,
        help="Number of diverse (<2000-prioritized) BOT accounts to fetch in --balance-v25 mode.",
    )
    parser.add_argument(
        "--v25-api-human-users",
        type=int,
        default=80,
        help="Number of local-Elo-matched human accounts to fetch in --balance-v25 mode.",
    )
    parser.add_argument(
        "--v25-max-games-per-user",
        type=int,
        default=15,
        help="Max games fetched per BOT account in --balance-v25 mode.",
    )
    parser.add_argument(
        "--v25-max-human-games-per-user",
        type=int,
        default=10,
        help="Max games fetched per human account in --balance-v25 mode.",
    )
    parser.add_argument(
        "--v25-max-mimic-bots",
        type=int,
        default=4,
        help="Cap on human-mimicry BOT accounts (maia*, leela*-humanized) in --balance-v25 mode.",
    )
    parser.add_argument(
        "--include-move-uci",
        action="store_true",
        help="Include canonical UCI move strings (auto-enabled by --balance-v25 for Maia FEN replay).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for building the %eval subset and printing its audit."""
    args = parse_args(argv)
    want_uci = bool(args.include_move_uci or args.balance_v25)

    print(f"[stage 1] Streaming {args.input} (max_games={args.max_games}, include_move_uci={want_uci})...")
    eval_moves_df, audit_games_df, loader_stats = stream_local_eval_games(
        pgn_path=args.input,
        max_games=args.max_games,
        min_moves=args.min_moves,
        include_move_uci=want_uci,
    )

    api_stats: dict | None = None
    split_bot_counts = _count_eval_bot_games_by_split(
        eval_moves_df,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.seed,
    )
    needs_api = (
        split_bot_counts["val"] < args.min_bot_per_split
        or split_bot_counts["test"] < args.min_bot_per_split
    )

    if args.balance_v25:
        print(
            "[stage 2 / --balance-v25] Pulling diverse <2000 BOTs and local-Elo-matched "
            "lichess_api humans (symmetric move_uci capture enabled)..."
        )
        _, human_by_band = _collect_candidate_users(audit_games_df)
        existing_ids = set(audit_games_df["game_id"]) if not audit_games_df.empty else set()
        token = os.environ.get("LICHESS_TOKEN")

        api_moves_df, api_audit_df, api_stats = fetch_api_backfill_v25(
            existing_game_ids=existing_ids,
            local_audit_df=audit_games_df,
            human_candidates_by_band=human_by_band,
            n_low_elo_bot_users=args.v25_low_elo_bot_users,
            n_human_users=args.v25_api_human_users,
            max_games_per_bot=args.v25_max_games_per_user,
            max_games_per_human=args.v25_max_human_games_per_user,
            max_mimic_bots=args.v25_max_mimic_bots,
            delay_sec=args.api_delay_sec,
            min_moves=args.min_moves,
            random_state=args.seed,
            token=token,
            discover_online_bots=not args.no_discover_online_bots,
            include_move_uci=want_uci,
        )
        if not api_moves_df.empty:
            eval_moves_df = pd.concat([eval_moves_df, api_moves_df], ignore_index=True)
        if not api_audit_df.empty:
            audit_games_df = pd.concat([audit_games_df, api_audit_df], ignore_index=True)
    elif args.force_api or (args.fetch_api and needs_api):
        print(
            f"[stage 2] Local val/test BOT counts={split_bot_counts} "
            f"(target >= {args.min_bot_per_split}); starting rate-limit-safe Lichess API backfill..."
        )
        bot_candidates, human_by_band = _collect_candidate_users(audit_games_df)
        bot_audit = audit_games_df[audit_games_df["has_bot"] == 1]
        bot_band_weights = (
            bot_audit["elo_band"].value_counts(normalize=True).to_dict()
            if not bot_audit.empty
            else {}
        )
        existing_ids = set(audit_games_df["game_id"]) if not audit_games_df.empty else set()
        token = os.environ.get("LICHESS_TOKEN")

        api_moves_df, api_audit_df, api_stats = fetch_api_backfill(
            existing_game_ids=existing_ids,
            bot_candidates=bot_candidates,
            human_candidates_by_band=human_by_band,
            bot_band_weights=bot_band_weights,
            n_bot_users=args.api_bot_users,
            n_human_users=args.api_human_users,
            max_games_per_user=args.api_max_games_per_user,
            delay_sec=args.api_delay_sec,
            min_moves=args.min_moves,
            random_state=args.seed,
            token=token,
            discover_online_bots=not args.no_discover_online_bots,
            include_move_uci=want_uci,
        )
        if not api_moves_df.empty:
            eval_moves_df = pd.concat([eval_moves_df, api_moves_df], ignore_index=True)
        if not api_audit_df.empty:
            audit_games_df = pd.concat([audit_games_df, api_audit_df], ignore_index=True)

    if not eval_moves_df.empty:
        # Ensure is_human_mimic_bot is always present and strictly False for humans.
        eval_moves_df["is_human_mimic_bot"] = tag_human_mimic_bots(eval_moves_df)

    eval_split_df = split_and_match_eval_dataset(
        eval_moves_df,
        test_size=args.test_size,
        val_size=args.val_size,
        human_to_bot_ratio=args.human_to_bot_ratio,
        random_state=args.seed,
    )

    report = build_bias_audit_report(
        audit_games_df=audit_games_df,
        eval_split_df=eval_split_df,
        min_bot_per_split=args.min_bot_per_split,
        loader_stats=loader_stats,
        api_stats=api_stats,
    )
    print(report)

    if args.dry_run:
        print("\n[dry-run] Skipping Parquet write.")
        return 0

    to_save = eval_split_df if args.keep_unmatched else eval_split_df[eval_split_df["is_matched"]].copy()
    save_eval_subset(to_save, args.output)
    print(f"\n[saved] {len(to_save):,} rows ({to_save['game_id'].nunique():,} games) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
