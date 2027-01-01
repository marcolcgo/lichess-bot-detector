"""Unit tests for src/fetch_eval_games.py focusing on leakage and null %eval handling."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.fetch_eval_games import (  # noqa: E402
    build_bias_audit_report,
    is_human_mimic_bot_username,
    parse_args,
    split_and_match_eval_dataset,
    stream_local_eval_games,
    tag_human_mimic_bots,
)


def _make_pgn_game(
    game_id: str,
    white: str,
    black: str,
    white_elo: int,
    black_elo: int,
    time_control: str = "180+0",
    white_title: str | None = None,
    with_eval: bool = True,
    with_clk: bool = True,
    drop_last_eval: bool = False,
) -> str:
    lines = [
        '[Event "Rated Blitz game"]',
        f'[Site "https://lichess.org/{game_id}"]',
        '[Result "1-0"]',
        f'[White "{white}"]',
        f'[Black "{black}"]',
        f'[WhiteElo "{white_elo}"]',
        f'[BlackElo "{black_elo}"]',
        f'[TimeControl "{time_control}"]',
    ]
    if white_title:
        lines.append(f'[WhiteTitle "{white_title}"]')

    moves = ["e4", "e5", "Nf3", "Nc6", "Bb5", "a6"]
    tokens = []
    for i, san in enumerate(moves):
        ply = i + 1
        comments = []
        if with_eval and not (drop_last_eval and i == len(moves) - 1):
            comments.append(f"[%eval {0.2 + 0.05 * i:.2f}]")
        if with_clk:
            comments.append(f"[%clk 0:02:{59 - i:02d}]")
        prefix = f"{(ply + 1) // 2}. " if ply % 2 == 1 else f"{ply // 2}... "
        comment_str = f" {{ {' '.join(comments)} }}" if comments else ""
        tokens.append(f"{prefix}{san}{comment_str}")

    lines.append("")
    lines.append(" ".join(tokens) + " 1-0")
    return "\n".join(lines) + "\n\n"


def _write_zst(path: Path, text: str) -> None:
    path.write_bytes(zstd.ZstdCompressor().compress(text.encode("utf-8")))


def test_stream_local_eval_games_excludes_no_eval_and_preserves_null_eval(tmp_path):
    pgn = (
        # BOT game with %eval + %clk, but last ply omits %eval (must remain NaN, not imputed).
        _make_pgn_game(
            "BOT_ANALYZED_1", "bot_alpha", "hum_opp1", 2100, 2050,
            white_title="BOT", with_eval=True, with_clk=True, drop_last_eval=True,
        )
        # BOT game with %clk only (must NOT enter eval subset, MUST enter audit table).
        + _make_pgn_game(
            "BOT_NOEVAL_1", "bot_beta", "hum_opp2", 2100, 2050,
            white_title="BOT", with_eval=False, with_clk=True,
        )
        # Human game with %eval only, missing %clk (must NOT enter eval subset).
        + _make_pgn_game(
            "HUM_NOCLK_1", "hum_a", "hum_b", 2100, 2080,
            with_eval=True, with_clk=False,
        )
        # Human game with %eval + %clk (must enter eval subset).
        + _make_pgn_game(
            "HUM_ANALYZED_1", "hum_c", "hum_d", 2100, 2090,
            with_eval=True, with_clk=True,
        )
    )
    sample_path = tmp_path / "sample.pgn.zst"
    _write_zst(sample_path, pgn)

    eval_df, audit_df, stats = stream_local_eval_games(sample_path, max_games=None, min_moves=6)

    assert stats["games_seen"] == 4
    assert stats["complete_games"] == 4
    assert stats["eval_clk_games"] == 2
    assert set(eval_df["game_id"]) == {"BOT_ANALYZED_1", "HUM_ANALYZED_1"}
    assert eval_df["has_eval"].all()
    assert eval_df["has_clk"].all()

    # The dropped %eval on ply 6 of BOT_ANALYZED_1 must stay NaN (zero imputation).
    bot_last = eval_df[(eval_df["game_id"] == "BOT_ANALYZED_1") & (eval_df["ply"] == 6)]
    assert len(bot_last) == 1
    assert np.isnan(bot_last["eval_cp"].iloc[0])

    # Audit table tracks all 4 complete games, including the excluded BOT_NOEVAL_1.
    assert set(audit_df["game_id"]) == {"BOT_ANALYZED_1", "BOT_NOEVAL_1", "HUM_NOCLK_1", "HUM_ANALYZED_1"}
    assert int(audit_df[audit_df["has_bot"] == 1]["has_eval"].sum()) == 1


def test_split_and_match_prevents_game_id_leakage_and_rejects_no_eval(tmp_path):
    parts = []
    # 10 analyzed BOT games across two accounts + 20 matching human games + 10 mismatched low-Elo humans.
    for i in range(10):
        bot_name = "bot_a" if i % 2 == 0 else "bot_b"
        parts.append(
            _make_pgn_game(
                f"BOT_{i}", bot_name, f"opp_{i}", 2100, 2050,
                time_control="180+0", white_title="BOT", with_eval=True, with_clk=True,
            )
        )
    for i in range(20):
        parts.append(
            _make_pgn_game(
                f"HUM_MATCH_{i}", f"hm_w_{i}", f"hm_b_{i}", 2150, 2120,
                time_control="180+0", with_eval=True, with_clk=True,
            )
        )
    for i in range(10):
        parts.append(
            _make_pgn_game(
                f"HUM_LOW_{i}", f"hl_w_{i}", f"hl_b_{i}", 1100, 1120,
                time_control="600+0", with_eval=True, with_clk=True,
            )
        )
    sample_path = tmp_path / "cohort.pgn.zst"
    _write_zst(sample_path, "".join(parts))

    eval_df, audit_df, stats = stream_local_eval_games(sample_path, max_games=None, min_moves=6)

    # Reject any accidental has_eval == False row before splitting.
    bad_df = eval_df.copy()
    bad_df.loc[0, "has_eval"] = False
    with pytest.raises(ValueError, match="has_eval == False"):
        split_and_match_eval_dataset(bad_df)

    split_df = split_and_match_eval_dataset(
        eval_df, test_size=0.2, val_size=0.2, human_to_bot_ratio=5.0, random_state=42
    )

    train_ids = set(split_df[split_df["split"] == "train"]["game_id"])
    val_ids = set(split_df[split_df["split"] == "val"]["game_id"])
    test_ids = set(split_df[split_df["split"] == "test"]["game_id"])

    # Zero game_id leakage across splits.
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(train_ids | val_ids | test_ids) == 40

    # Unmatched low-Elo rapid games are never selected into the matched cohort.
    matched_ids = set(split_df[split_df["is_matched"]]["game_id"])
    assert not any(gid.startswith("HUM_LOW_") for gid in matched_ids)

    # Audit report renders all three required sections cleanly.
    report = build_bias_audit_report(
        audit_games_df=audit_df,
        eval_split_df=split_df,
        min_bot_per_split=50,
        loader_stats=stats,
    )
    assert "(a) %eval Coverage Rate" in report
    assert "(b) Elo-Band Balance" in report
    assert "(b) Time-Control Balance" in report
    assert "(c) Unique Username Counts" in report
    assert "(d) Source Balance & Human-Mimicry BOT Audit" in report
    assert "BELOW TARGET" in report


def test_human_mimic_bot_tagging_and_uci_and_balance_v25_args(tmp_path):
    # Username pattern checks: maia* and humanized leela match; classical-leela does not.
    assert is_human_mimic_bot_username("maia1") is True
    assert is_human_mimic_bot_username("maia5") is True
    assert is_human_mimic_bot_username("LevyMaia") is True
    assert is_human_mimic_bot_username("leela-humanized") is True
    assert is_human_mimic_bot_username("classical-leela") is False
    assert is_human_mimic_bot_username("Stockfish") is False

    # Human usernames containing "maia" must NEVER be tagged as mimic BOTs.
    df = pd.DataFrame(
        [
            {"player_username": "maia1", "is_bot": 1},
            {"player_username": "maia_human_fan", "is_bot": 0},
            {"player_username": "leela-humanized", "is_bot": 1},
            {"player_username": "classical-leela", "is_bot": 1},
        ]
    )
    tags = tag_human_mimic_bots(df)
    assert tags.tolist() == [True, False, True, False]

    # Symmetric UCI capture when include_move_uci=True.
    sample_path = tmp_path / "uci.pgn.zst"
    _write_zst(
        sample_path,
        _make_pgn_game(
            "UCI_BOT_1", "maia1", "hum_x", 1550, 1560,
            white_title="BOT", with_eval=True, with_clk=True,
        ),
    )
    eval_df, audit_df, _ = stream_local_eval_games(sample_path, include_move_uci=True)
    assert "move_uci" in eval_df.columns
    assert eval_df.sort_values("ply")["move_uci"].tolist()[:2] == ["e2e4", "e7e5"]
    assert bool(eval_df.loc[eval_df["is_white"] == 1, "is_human_mimic_bot"].all())
    assert bool((~eval_df.loc[eval_df["is_white"] == 0, "is_human_mimic_bot"]).all())
    assert bool(audit_df["white_is_mimic_bot"].iloc[0]) is True

    # --balance-v25 CLI flags parse cleanly.
    args = parse_args(["--balance-v25", "--v25-low-elo-bot-users", "30", "--v25-api-human-users", "60"])
    assert args.balance_v25 is True
    assert args.v25_low_elo_bot_users == 30
    assert args.v25_api_human_users == 60
