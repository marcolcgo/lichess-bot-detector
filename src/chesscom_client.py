"""Polite Chess.com Published Data API client and optional local Stockfish enrichment.

Design guarantees:
- Uses a clear ``User-Agent`` header per Chess.com PubAPI guidelines.
- Cleanly maps 404, 429, network timeouts, and empty archives to user-friendly errors.
- Preserves ``%clk`` annotations and NEVER fabricates ``%eval`` tags. Games without
  computer analysis stay unmarked so downstream inference transparently flags them
  as Experimental / Limited (Clock-Only).
- Optional Stockfish ``%eval`` enrichment runs strictly behind an explicit flag and
  falls back untouched if no local Stockfish binary is installed.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
import re
import shutil
from typing import Any

import chess
import chess.engine
import chess.pgn
import requests

from src.preprocessing import parse_time_control

# Clear User-Agent per Chess.com PubAPI guidelines.
CHESSCOM_USER_AGENT = (
    "chess-ml-v25-detector/1.0 "
    "(https://github.com/marcocremades/chess-ml; contact: chess-ml-detector)"
)
CHESSCOM_API_BASE = "https://api.chess.com/pub/player"
VALID_TIME_CONTROLS: tuple[str, ...] = ("bullet", "blitz", "rapid", "classical", "daily")

# Chess.com usernames allow letters, digits, underscores, and hyphens (up to 35 chars).
_CHESSCOM_USERNAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,35}$")


class ChessComAPIError(Exception):
    """Structured error raised when fetching games from the Chess.com PubAPI fails."""

    def __init__(
        self,
        user_message: str,
        status_code: int | None = None,
        is_rate_limit: bool = False,
        is_timeout: bool = False,
        is_empty: bool = False,
    ) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.status_code = status_code
        self.is_rate_limit = is_rate_limit
        self.is_timeout = is_timeout
        self.is_empty = is_empty


def _normalize_tc_filter(time_control: str | None) -> str | None:
    """Normalize an optional Chess.com time-control filter string."""
    if time_control is None:
        return None
    cleaned = str(time_control).strip().lower()
    if not cleaned or cleaned in {"all", "all live", "any"}:
        return None
    if cleaned not in VALID_TIME_CONTROLS:
        raise ValueError(
            f"Unsupported time_control={time_control!r}; expected one of {VALID_TIME_CONTROLS} or None."
        )
    return cleaned


def _request_json(
    sess: requests.Session,
    url: str,
    headers: dict[str, str],
    timeout_sec: float,
    clean_user: str,
) -> tuple[int, dict[str, Any]]:
    """Issue a GET request against Chess.com PubAPI with consistent error translation."""
    try:
        resp = sess.get(url, headers=headers, timeout=timeout_sec)
    except requests.Timeout as exc:
        raise ChessComAPIError(
            "Chess.com took too long to respond (timeout). Please try again in a moment "
            "or paste a PGN directly.",
            is_timeout=True,
        ) from exc
    except requests.RequestException as exc:
        raise ChessComAPIError(
            "Could not reach Chess.com (network error). Check your connection or try a "
            "built-in example / pasted PGN."
        ) from exc

    if resp.status_code == 404:
        raise ChessComAPIError(
            f"Chess.com account '{clean_user}' was not found. Double-check the spelling.",
            status_code=404,
        )
    if resp.status_code == 429:
        raise ChessComAPIError(
            "Chess.com rate limit reached (HTTP 429). Please wait about 60 seconds before "
            "trying again, or paste/upload a PGN directly.",
            status_code=429,
            is_rate_limit=True,
        )
    if resp.status_code != 200:
        raise ChessComAPIError(
            f"Chess.com returned an unexpected error (HTTP {resp.status_code}). "
            "Please try again later or paste a PGN directly.",
            status_code=resp.status_code,
        )

    try:
        payload = resp.json()
    except ValueError as exc:
        raise ChessComAPIError(
            "Chess.com returned an unreadable response. Please try again later.",
            status_code=resp.status_code,
        ) from exc
    if not isinstance(payload, dict):
        raise ChessComAPIError(
            "Chess.com returned an unexpected response format. Please try again later.",
            status_code=resp.status_code,
        )
    return resp.status_code, payload


def fetch_chesscom_games(
    username: str,
    max_games: int = 10,
    time_control: str | None = None,
    timeout_sec: float = 20.0,
    max_archive_months: int = 6,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Fetch up to N (1–10) recent standard chess games for a Chess.com username.

    Walks monthly archive URLs newest-first using Chess.com's Published Data API:
    ``https://api.chess.com/pub/player/{username}/games/archives``.

    Returns a JSON/pickle-friendly dict so ``@st.cache_data(ttl=600)`` can cache it.
    """
    clean_user = (username or "").strip()
    if not clean_user:
        raise ChessComAPIError("Please enter a Chess.com username before running an analysis.")
    if not _CHESSCOM_USERNAME_RE.match(clean_user):
        raise ChessComAPIError(
            f"'{clean_user}' doesn't look like a valid Chess.com username "
            "(use letters, numbers, underscores, or hyphens only)."
        )

    tc_norm = _normalize_tc_filter(time_control)
    n_games = max(1, min(10, int(max_games)))
    # Chess.com PubAPI requires lowercase usernames in endpoint URLs.
    clean_lower = clean_user.lower()
    headers = {
        "User-Agent": CHESSCOM_USER_AGENT,
        "Accept": "application/json",
    }
    sess = session or requests.Session()

    archives_url = f"{CHESSCOM_API_BASE}/{clean_lower}/games/archives"
    _, archives_payload = _request_json(sess, archives_url, headers, timeout_sec, clean_user)
    archives = archives_payload.get("archives") or []
    if not archives:
        raise ChessComAPIError(
            f"No game archives were found for Chess.com player '{clean_user}'.",
            status_code=200,
            is_empty=True,
        )

    collected: list[dict[str, Any]] = []
    archives_checked = 0

    for month_url in list(reversed(archives))[: max(1, int(max_archive_months))]:
        if len(collected) >= n_games:
            break
        archives_checked += 1
        try:
            _, month_payload = _request_json(sess, str(month_url), headers, timeout_sec, clean_user)
        except ChessComAPIError as exc:
            # Skip a single missing monthly archive while still failing on rate-limit/timeout/network.
            if exc.status_code == 404:
                continue
            raise

        month_games = month_payload.get("games") or []
        for g in reversed(month_games):
            if len(collected) >= n_games:
                break
            if not isinstance(g, dict):
                continue

            # Keep only standard chess with non-empty PGN text.
            rules = str(g.get("rules", "chess")).strip().lower()
            if rules and rules != "chess":
                continue
            pgn = str(g.get("pgn") or "").strip()
            if not pgn:
                continue

            raw_tc_class = str(g.get("time_class") or "").strip().lower()
            if not raw_tc_class:
                _, _, inferred_tc = parse_time_control(g.get("time_control"))
                raw_tc_class = inferred_tc if inferred_tc != "other" else ""

            # Exclude daily correspondence games by default because multi-day clocks
            # are out-of-scope for live pacing analysis.
            if raw_tc_class == "daily" and tc_norm != "daily":
                continue
            if tc_norm is not None and raw_tc_class != tc_norm:
                continue

            white_info = g.get("white") if isinstance(g.get("white"), dict) else {}
            black_info = g.get("black") if isinstance(g.get("black"), dict) else {}

            collected.append(
                {
                    "pgn": pgn,
                    "url": str(g.get("url") or ""),
                    "time_class": raw_tc_class or "unknown",
                    "time_control": str(g.get("time_control") or ""),
                    "end_time": g.get("end_time"),
                    "rated": bool(g.get("rated", False)),
                    "white_username": str(white_info.get("username") or ""),
                    "white_rating": white_info.get("rating"),
                    "black_username": str(black_info.get("username") or ""),
                    "black_rating": black_info.get("rating"),
                    "has_clk": "%clk" in pgn,
                    "has_eval": "%eval" in pgn,
                }
            )

    if not collected:
        tc_msg = f" {tc_norm}" if tc_norm else " recent live"
        raise ChessComAPIError(
            f"No{tc_msg} standard chess games were found for Chess.com player '{clean_user}' "
            f"across the last {archives_checked} archive month(s).",
            status_code=200,
            is_empty=True,
        )

    return {
        "username": clean_user,
        "source": "chesscom",
        "time_control_filter": tc_norm,
        "archives_checked": archives_checked,
        "games": collected,
        "pgn_text": "\n\n".join(item["pgn"] for item in collected),
        "n_games": len(collected),
        "n_games_with_clk": sum(1 for item in collected if item["has_clk"]),
        "n_games_with_eval": sum(1 for item in collected if item["has_eval"]),
    }


def find_stockfish_binary(stockfish_path: str | Path | None = None) -> str | None:
    """Locate an installed Stockfish UCI executable without installing anything."""
    candidates: list[str] = []
    if stockfish_path:
        candidates.append(str(stockfish_path))
    env_path = os.environ.get("STOCKFISH_PATH")
    if env_path:
        candidates.append(env_path)

    for cand in candidates:
        p = Path(cand)
        if p.exists() and os.access(p, os.X_OK):
            return str(p)
    return shutil.which("stockfish")


def _format_white_eval_tag(score: chess.engine.PovScore) -> str | None:
    """Format a White-relative UCI engine score as a PGN ``[%eval ...]`` tag."""
    w_score = score.white()
    mate_in = w_score.mate()
    if mate_in is not None:
        return f"[%eval #{mate_in}]"
    cp_val = w_score.score()
    if cp_val is None:
        return None
    return f"[%eval {cp_val / 100.0:.2f}]"


def enrich_pgn_with_stockfish(
    pgn_text: str,
    enabled: bool = False,
    stockfish_path: str | Path | None = None,
    depth: int = 12,
    time_limit_sec: float = 0.08,
    max_plies_per_game: int = 160,
    engine_factory: Any | None = None,
) -> tuple[str, dict[str, Any]]:
    """Optionally enrich PGN games lacking ``%eval`` tags using local Stockfish.

    Strict anti-fabrication rule:
    - If ``enabled=False``, or if no Stockfish binary is installed, or if the engine
      raises an error, the original ``pgn_text`` is returned untouched with zero
      synthetic ``%eval`` tags.
    """
    if not enabled:
        return pgn_text, {
            "requested": False,
            "applied": False,
            "games_enriched": 0,
            "moves_evaluated": 0,
            "stockfish_path": None,
            "message": "Optional Stockfish evaluation enrichment is off.",
        }

    binary: str | None = None
    if engine_factory is None:
        binary = find_stockfish_binary(stockfish_path)
        if binary is None:
            return pgn_text, {
                "requested": True,
                "applied": False,
                "games_enriched": 0,
                "moves_evaluated": 0,
                "stockfish_path": None,
                "message": (
                    "Stockfish is not installed in this environment. No move evaluations were "
                    "added or fabricated — games without computer analysis will be screened in "
                    "Experimental / Limited (Clock-Only) mode."
                ),
            }

    games: list[chess.pgn.Game] = []
    text_io = io.StringIO(pgn_text or "")
    while True:
        game = chess.pgn.read_game(text_io)
        if game is None:
            break
        games.append(game)

    if not games:
        return pgn_text, {
            "requested": True,
            "applied": False,
            "games_enriched": 0,
            "moves_evaluated": 0,
            "stockfish_path": binary,
            "message": "No valid PGN games found for Stockfish analysis.",
        }

    games_enriched = 0
    moves_evaluated = 0
    limit = chess.engine.Limit(depth=int(depth), time=float(time_limit_sec))
    engine = None

    try:
        engine = (
            engine_factory()
            if engine_factory is not None
            else chess.engine.SimpleEngine.popen_uci(binary)
        )
        for game in games:
            board = game.board()
            node = game.next()
            ply = 0
            game_touched = False
            while node is not None and node.move is not None:
                ply += 1
                board.push(node.move)
                joined_comments = " ".join(node.comments or []).strip()
                if ply <= max_plies_per_game and "%eval" not in joined_comments:
                    info = engine.analyse(board, limit)
                    score = info.get("score") if isinstance(info, dict) else None
                    tag = _format_white_eval_tag(score) if score is not None else None
                    if tag:
                        # chess==2.1.0 stores PGN comments as a list of strings.
                        node.comments = [f"{tag} {joined_comments}".strip()]
                        moves_evaluated += 1
                        game_touched = True
                node = node.next()
            if game_touched:
                games_enriched += 1
    except Exception as exc:
        # Never return half-fabricated or broken PGN output when the engine fails.
        return pgn_text, {
            "requested": True,
            "applied": False,
            "games_enriched": 0,
            "moves_evaluated": 0,
            "stockfish_path": binary,
            "message": (
                f"Optional Stockfish analysis could not complete ({type(exc).__name__}). "
                "Original games were kept untouched without fabricated evaluations."
            ),
        }
    finally:
        if engine is not None:
            try:
                engine.quit()
            except Exception:
                pass

    if moves_evaluated == 0:
        return pgn_text, {
            "requested": True,
            "applied": False,
            "games_enriched": 0,
            "moves_evaluated": 0,
            "stockfish_path": binary,
            "message": "All provided games already included computer move evaluations.",
        }

    exported: list[str] = []
    for game in games:
        exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=True)
        exported.append(game.accept(exporter).strip())

    return "\n\n".join(exported), {
        "requested": True,
        "applied": True,
        "games_enriched": games_enriched,
        "moves_evaluated": moves_evaluated,
        "stockfish_path": binary,
        "message": (
            f"Local Stockfish analyzed {moves_evaluated} move(s) across "
            f"{games_enriched} game(s) (depth {depth})."
        ),
    }
