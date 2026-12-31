"""Unit tests for src/preprocessing.py."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing import (  # noqa: E402
    load_moves_dataset,
    parse_clk_seconds,
    parse_eval_cp,
    parse_time_control,
    sample_train_games,
    sample_train_games_elo_matched,
    split_by_game_id,
)

SAMPLE_PGN = """\
[Event "Rated Blitz game"]
[Site "https://lichess.org/game/BOT00001"]
[Result "1-0"]
[WhiteTitle "BOT"]
[WhiteElo "2500"]
[BlackElo "2000"]
[TimeControl "180+2"]

1. e4 { [%eval 0.20] [%clk 0:03:00] } 1... e5 { [%eval 0.25] [%clk 0:02:58] } 2. Nf3 { [%eval 0.30] [%clk 0:02:57] } 2... Nc6 { [%eval #3] [%clk 0:02:55] } 3. Bb5 { [%eval #-2] [%clk 0:02:54] } 3... a6 { [%clk 0:02:50] } 1-0

[Event "Rated Rapid game"]
[Site "https://lichess.org/game/HUM00001"]
[Result "0-1"]
[WhiteElo "1500"]
[BlackElo "1520"]
[TimeControl "600+0"]

1. d4 { [%clk 0:10:00] } 1... d5 { [%clk 0:09:58] } 2. c4 { [%clk 0:09:55] } 2... e6 { [%clk 0:09:50] } 3. Nc3 { [%clk 0:09:45] } 3... Nf6 { [%clk 0:09:40] } 0-1

[Event "Short aborted game"]
[Site "https://lichess.org/game/SHORT001"]
[Result "1-0"]
[WhiteElo "1500"]
[BlackElo "1500"]
[TimeControl "60+0"]

1. e4 { [%clk 0:01:00] } 1... e5 { [%clk 0:01:00] } 1-0
"""


def _write_zst(path: Path, text: str) -> None:
    path.write_bytes(zstd.ZstdCompressor().compress(text.encode("utf-8")))


def test_parse_time_control_categories():
    assert parse_time_control("60+0") == (60.0, 0.0, "bullet")
    assert parse_time_control("180+2") == (180.0, 2.0, "blitz")
    assert parse_time_control("600+0") == (600.0, 0.0, "rapid")
    assert parse_time_control("1800+0") == (1800.0, 0.0, "classical")
    base, inc, cat = parse_time_control("-")
    assert np.isnan(base) and np.isnan(inc) and cat == "other"


def test_parse_clk_and_eval_annotations():
    assert parse_clk_seconds(["[%clk 0:03:05]"]) == pytest.approx(185.0)
    assert parse_clk_seconds(["[%clk 1:00:00.5]"]) == pytest.approx(3600.5)
    assert np.isnan(parse_clk_seconds(["no clock here"]))

    assert parse_eval_cp(["[%eval 0.45]"]) == pytest.approx(0.45)
    assert parse_eval_cp(["[%eval -1.2]"]) == pytest.approx(-1.2)
    assert parse_eval_cp(["[%eval #3]"]) == pytest.approx(100.0)
    assert parse_eval_cp(["[%eval #-2]"]) == pytest.approx(-100.0)
    assert np.isnan(parse_eval_cp(["[%clk 0:03:00]"]))


def test_load_moves_dataset_no_eval_and_leakage_columns(tmp_path):
    path = tmp_path / "sample.pgn.zst"
    _write_zst(path, SAMPLE_PGN)

    moves_df, stats = load_moves_dataset(path, min_moves=6, include_eval=False)

    assert stats["games_seen"] == 3
    assert stats["games_kept"] == 2
    assert stats["total_moves"] == 12
    assert stats["truncation_error"] is None

    # Primary model excludes %eval and any title/outcome headers that would leak labels.
    for forbidden in ("eval_cp", "WhiteTitle", "BlackTitle", "Result", "Termination"):
        assert forbidden not in moves_df.columns

    # Verify BOT label is attached only to the BOT side's plies (White in BOT00001).
    bot_game = moves_df[moves_df["game_id"] == "BOT00001"].reset_index(drop=True)
    assert bot_game[bot_game["is_white"] == 1]["is_bot"].tolist() == [1, 1, 1]
    assert bot_game[bot_game["is_white"] == 0]["is_bot"].tolist() == [0, 0, 0]

    # Think time for White's ply 3: prev_clk(180) + inc(2) - clk(177) = 5s.
    assert bot_game.loc[2, "think_time_sec"] == pytest.approx(5.0)
    assert bot_game.loc[0, "elo_diff"] == pytest.approx(500.0)


def test_load_moves_dataset_include_eval(tmp_path):
    path = tmp_path / "sample.pgn.zst"
    _write_zst(path, SAMPLE_PGN)

    moves_df, _ = load_moves_dataset(path, min_moves=6, include_eval=True)
    bot_game = moves_df[moves_df["game_id"] == "BOT00001"].reset_index(drop=True)
    assert "eval_cp" in moves_df.columns
    assert bot_game.loc[0, "eval_cp"] == pytest.approx(0.20)
    assert bot_game.loc[3, "eval_cp"] == pytest.approx(100.0)
    assert bot_game.loc[4, "eval_cp"] == pytest.approx(-100.0)
    assert np.isnan(bot_game.loc[5, "eval_cp"])


def test_split_by_game_id_prevents_leakage():
    rows = []
    for g in range(10):
        for p in range(4):
            rows.append({"game_id": f"g{g}", "ply": p + 1, "is_bot": int(g < 2)})
    df = pd.DataFrame(rows)

    train_df, val_df, test_df = split_by_game_id(df, test_size=0.2, val_size=0.2, random_state=42)

    train_ids = set(train_df["game_id"])
    val_ids = set(val_df["game_id"])
    test_ids = set(test_df["game_id"])
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(train_df) + len(val_df) + len(test_df) == len(df)


def test_sample_train_games_keeps_all_bot_games():
    rows = []
    for g in range(25):
        is_bot = int(g < 2)  # 2 BOT games, 23 human games
        for p in range(3):
            rows.append({"game_id": f"g{g}", "ply": p + 1, "is_bot": is_bot})
    train_df = pd.DataFrame(rows)

    sampled = sample_train_games(train_df, human_to_bot_ratio=5.0, random_state=42)
    game_counts = sampled.groupby("game_id").size()

    # Keep both BOT games + 10 sampled human games (2 * 5), all as whole games (3 plies each).
    assert len(game_counts) == 12
    assert (game_counts == 3).all()
    assert {"g0", "g1"}.issubset(set(sampled["game_id"]))


def test_sample_train_games_elo_matched_balances_by_bin():
    rows = []
    # 1 BOT game in 2500+ (white=BOT at 2600, black=human at 2100 -> bot Elo is 2600).
    for ply in range(1, 5):
        is_white = ply % 2 == 1
        rows.append({
            "game_id": "bot_high",
            "ply": ply,
            "player_elo": 2600.0 if is_white else 2100.0,
            "is_bot": int(is_white),
        })
    # 100 low-Elo human games (<1500) that should NOT be sampled (no BOT games in that bin).
    for g in range(100):
        for ply in range(1, 5):
            rows.append({
                "game_id": f"hum_low_{g}",
                "ply": ply,
                "player_elo": 1200.0,
                "is_bot": 0,
            })
    # 3 high-Elo human games (2500+); fewer than ratio=5, so all 3 should be kept.
    for g in range(3):
        for ply in range(1, 5):
            rows.append({
                "game_id": f"hum_high_{g}",
                "ply": ply,
                "player_elo": 2550.0,
                "is_bot": 0,
            })
    train_df = pd.DataFrame(rows)

    sampled = sample_train_games_elo_matched(
        train_df,
        human_to_bot_ratio=5.0,
        elo_bins=(0, 1500, 2000, 2500, 4000),
        random_state=42,
    )
    kept_ids = set(sampled["game_id"])

    # Whole games only: BOT game + all 3 available 2500+ human games, zero <1500 games.
    assert kept_ids == {"bot_high", "hum_high_0", "hum_high_1", "hum_high_2"}
    assert (sampled.groupby("game_id").size() == 4).all()
