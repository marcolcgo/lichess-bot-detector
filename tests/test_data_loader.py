"""Unit tests for src/data_loader.py using small synthetic .pgn.zst samples."""

from pathlib import Path
import sys

import pandas as pd
import zstandard as zstd

# Allow importing from src/ when pytest runs from the repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import load_games_summary  # noqa: E402


SAMPLE_PGN = """\
[Event "Rated Blitz game"]
[Site "https://lichess.org/game/BOT12345"]
[Result "1-0"]
[WhiteTitle "BOT"]
[WhiteElo "2600"]
[BlackElo "2100"]
[TimeControl "180+0"]

1. e4 { [%eval 0.25] [%clk 0:03:00] } 1... e5 { [%eval 0.30] [%clk 0:03:00] } 2. Nf3 { [%eval 0.20] [%clk 0:02:58] } 1-0

[Event "Rated Rapid game"]
[Result "0-1"]
[WhiteElo "1450"]
[BlackElo "1480"]
[TimeControl "600+0"]

1. d4 { [%clk 0:10:00] } 1... d5 { [%clk 0:09:59] } 0-1

[Event "Unfinished game"]
[Site "https://lichess.org/game/UNFIN001"]
[Result "*"]
[WhiteElo "1500"]
[BlackElo "1500"]
[TimeControl "60+0"]

1. e4 { [%clk 0:01:00] } *

[Event "Truncated mid-comment"]
[Site "https://lichess.org/game/TRUNC001"]
[Result "1-0"]
[WhiteElo "1600"]
[BlackElo "1600"]
[TimeControl "180+0"]

1. e4 { [%eval 0.2] [%clk 0:03:00] } 1... e5 { [%eval 0.3] [%clk 0:0
"""


def _write_zst(path: Path, text: str) -> None:
    compressor = zstd.ZstdCompressor()
    path.write_bytes(compressor.compress(text.encode("utf-8")))


def test_load_games_summary_filters_and_preserves_metadata(tmp_path):
    sample_path = tmp_path / "sample.pgn.zst"
    _write_zst(sample_path, SAMPLE_PGN)

    df, stats = load_games_summary(sample_path)

    # 4 games in file: 2 complete kept, 2 skipped (Result "*" and mid-comment cutoff).
    assert stats["total_seen"] == 4
    assert stats["complete"] == 2
    assert stats["skipped"] == 2
    assert stats["truncation_error"] is None
    assert len(df) == 2

    # First game: Lichess game_id, BOT title, both %clk and %eval present.
    bot_game = df.iloc[0]
    assert bot_game["game_id"] == "BOT12345"
    assert bot_game["WhiteTitle"] == "BOT"
    assert pd.isna(bot_game["BlackTitle"])
    assert bot_game["WhiteElo"] == "2600"
    assert bot_game["BlackElo"] == "2100"
    assert bot_game["TimeControl"] == "180+0"
    assert bot_game["n_moves"] == 3
    assert bot_game["clk_moves"] == 3
    assert bot_game["eval_moves"] == 3
    assert bool(bot_game["has_clk"]) is True
    assert bool(bot_game["has_eval"]) is True

    # Second game: no Site URL -> fallback game_id uses stream index; %clk only.
    human_game = df.iloc[1]
    assert human_game["game_id"] == "game_1"
    assert pd.isna(human_game["WhiteTitle"])
    assert pd.isna(human_game["BlackTitle"])
    assert human_game["n_moves"] == 2
    assert human_game["clk_moves"] == 2
    assert human_game["eval_moves"] == 0
    assert bool(human_game["has_clk"]) is True
    assert bool(human_game["has_eval"]) is False


def test_load_games_summary_handles_corrupt_zst_stream(tmp_path):
    bad_path = tmp_path / "corrupt.pgn.zst"
    bad_path.write_bytes(b"not a valid zstandard frame")

    df, stats = load_games_summary(bad_path)

    assert stats["truncation_error"] is not None
    assert stats["total_seen"] == 0
    assert stats["complete"] == 0
    assert df.empty
