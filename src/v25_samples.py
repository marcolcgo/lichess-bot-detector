"""Built-in sample PGN demos reconstructed strictly from the held-out v2.5 test split.

These lightweight inline PGNs let Streamlit Cloud visitors test the detector
in one click without hitting the Lichess API or committing data/processed/.
BOT/Title headers are intentionally omitted (and are never used as model features).
"""

from __future__ import annotations

SAMPLE_DEMOS: dict[str, dict[str, str]] = {
    'bot': {
        "label": 'Clear BOT Account (3 games)',
        "short_description": 'BattleBornThe1st (~1530 Elo) — 3 held-out test games showing flat, mechanical sub-second pacing.',
        "target_username": 'BattleBornThe1st',
        "expected_tier": 'Flagged',
        "pgn": """[Event "Rated Rapid game"]
[Site "https://lichess.org/7HG59rfE"]
[White "BattleBornThe1st"]
[Black "ChessFishIO-Noob"]
[Result "1-0"]
[WhiteElo "1544"]
[BlackElo "1535"]
[TimeControl "420+2"]

1. c4 { [%eval 0.11] [%clk 0:07:00] } c6 { [%eval 0.23] [%clk 0:07:00] } 2. Nc3 { [%eval 0.21] [%clk 0:07:02] } d5 { [%eval 0.22] [%clk 0:07:02] } 3. d4 { [%eval 0.20] [%clk 0:07:04] } Nf6 { [%eval 0.26] [%clk 0:07:03] } 4. Nf3 { [%eval 0.20] [%clk 0:07:06] } e6 { [%eval 0.12] [%clk 0:07:05] } 5. Bg5 { [%eval 0.10] [%clk 0:07:08] } dxc4 { [%eval 0.29] [%clk 0:07:06] } 6. e4 { [%eval 0.25] [%clk 0:07:10] } b5 { [%eval 0.38] [%clk 0:07:08] } 7. e5 { [%eval 0.47] [%clk 0:07:12] } h6 { [%eval 0.44] [%clk 0:07:09] } 8. Bd2 { [%eval -0.38] [%clk 0:07:14] } Nfd7 { [%eval -0.02] [%clk 0:07:10] } 9. b3 { [%eval -1.46] [%clk 0:07:16] } cxb3 { [%eval 0.22] [%clk 0:07:11] } 10. axb3 { [%eval 0.24] [%clk 0:07:18] } Nb6 { [%eval 0.71] [%clk 0:07:12] } 11. Ne4 { [%eval 0.60] [%clk 0:07:20] } N8d7 { [%eval 1.23] [%clk 0:07:13] } 12. Bd3 { [%eval 0.77] [%clk 0:07:22] } c5 { [%eval 2.63] [%clk 0:07:14] } 13. dxc5 { [%eval 0.15] [%clk 0:07:24] } Bxc5 { [%eval 1.88] [%clk 0:07:15] } 14. Bxb5 { [%eval 2.08] [%clk 0:07:26] } a6 { [%eval 5.30] [%clk 0:07:16] } 15. Bc6 { [%eval 5.25] [%clk 0:07:28] } O-O { [%eval 5.14] [%clk 0:07:17] } 16. b4 { [%eval 2.35] [%clk 0:07:30] } Be7 { [%eval 2.40] [%clk 0:07:17] } 17. Bxa8 { [%eval 2.23] [%clk 0:07:32] } Nxa8 { [%eval 2.03] [%clk 0:07:19] } 18. Qc2 { [%eval 1.25] [%clk 0:07:34] } Nab6 { [%eval 1.47] [%clk 0:07:20] } 19. Qc6 { [%eval 1.14] [%clk 0:07:36] } Nd5 { [%eval 1.60] [%clk 0:07:21] } 20. Qc4 { [%eval 1.35] [%clk 0:07:38] } f6 { [%eval 3.23] [%clk 0:07:22] } 21. Rc1 { [%eval 2.29] [%clk 0:07:40] } N7b6 { [%eval 2.73] [%clk 0:07:23] } 22. Qd3 { [%eval 2.20] [%clk 0:07:42] } fxe5 { [%eval 3.74] [%clk 0:07:24] } 23. O-O { [%eval 3.24] [%clk 0:07:44] } Nf4 { [%eval 3.24] [%clk 0:07:25] } 24. Qe3 { [%eval -0.29] [%clk 0:07:46] } Nbd5 { [%eval -0.08] [%clk 0:07:27] } 25. Qe1 { [%eval -0.33] [%clk 0:07:48] } Bb7 { [%eval 2.13] [%clk 0:07:28] } 26. Nxe5 { [%eval 2.09] [%clk 0:07:50] } Nd3 { [%eval 7.59] [%clk 0:07:28] } 27. Nxd3 { [%eval 7.63] [%clk 0:07:52] } Qb6 { [%eval 8.03] [%clk 0:07:29] } 28. Ndc5 { [%eval 7.83] [%clk 0:07:54] } Bxc5 { [%eval 8.25] [%clk 0:07:31] } 29. bxc5 { [%eval 8.32] [%clk 0:07:56] } Qc7 { [%eval 8.40] [%clk 0:07:32] } 30. f3 { [%eval 8.06] [%clk 0:07:58] } Nf6 { [%eval 8.39] [%clk 0:07:33] } 31. Nf2 { [%eval 8.01] [%clk 0:08:00] } e5 { [%eval 8.27] [%clk 0:07:34] } 32. Qd1 { [%eval 7.78] [%clk 0:08:02] } a5 { [%eval 8.26] [%clk 0:07:35] } 33. Re1 { [%eval 8.22] [%clk 0:08:04] } Nd5 { [%eval 8.35] [%clk 0:07:36] } 34. Qe2 { [%eval 8.52] [%clk 0:08:06] } Nf4 { [%eval 8.94] [%clk 0:07:37] } 35. Qd1 { [%eval 7.85] [%clk 0:08:07] } e4 { [%eval 8.97] [%clk 0:07:38] } 36. Qb3+ { [%eval 8.79] [%clk 0:08:09] } Rf7 { [%eval 9.15] [%clk 0:07:39] } 37. Rcd1 { [%eval 6.11] [%clk 0:08:11] } Qxc5 { [%eval 9.34] [%clk 0:07:40] } 38. Bxf4 { [%eval 9.58] [%clk 0:08:13] } exf3 { [%eval #1] [%clk 0:07:41] } 39. gxf3 { [%eval 10.80] [%clk 0:08:15] } Bd5 { [%eval #1] [%clk 0:07:43] } 40. Rxd5 { [%eval 16.48] [%clk 0:08:17] } Qa7 { [%eval #1] [%clk 0:07:44] } 41. Rd3 { [%eval #1] [%clk 0:08:19] } g5 { [%eval #1] [%clk 0:07:45] } 42. Bc1 { [%eval #1] [%clk 0:08:21] } h5 { [%eval #1] [%clk 0:07:46] } 43. Red1 { [%eval #1] [%clk 0:08:23] } a4 { [%eval #1] [%clk 0:07:47] } 44. Qd5 { [%eval 16.46] [%clk 0:08:25] } g4 { [%eval #1] [%clk 0:07:48] } 45. Qc4 { [%eval #1] [%clk 0:08:27] } gxf3 { [%eval #1] [%clk 0:07:49] } 46. Rd8+ { [%eval #1] [%clk 0:08:29] } Kg7 { [%eval #1] [%clk 0:07:51] } 47. Bb2+ { [%eval #1] [%clk 0:08:31] } Rf6 { [%eval #1] [%clk 0:07:52] } 48. Bxf6+ { [%eval #1] [%clk 0:08:33] } Kxf6 { [%eval #1] [%clk 0:07:53] } 49. Rf8+ { [%eval #1] [%clk 0:08:35] } Kg6 { [%eval #1] [%clk 0:07:54] } 50. Rd6+ { [%eval #1] [%clk 0:08:37] } Kg5 { [%eval #1] [%clk 0:07:55] } 51. h4# { [%eval #1] [%clk 0:08:37] } 1-0

[Event "Rated Rapid game"]
[Site "https://lichess.org/3SzIWpTs"]
[White "BubbleBot2"]
[Black "BattleBornThe1st"]
[Result "1-0"]
[WhiteElo "1528"]
[BlackElo "1505"]
[TimeControl "45+15"]

1. d4 { [%eval 0.15] [%clk 0:00:45] } d5 { [%eval 0.27] [%clk 0:00:45] } 2. Nc3 { [%eval -0.07] [%clk 0:01:00] } Nf6 { [%eval 0.00] [%clk 0:00:59] } 3. e3 { [%eval -0.19] [%clk 0:01:15] } c5 { [%eval -0.13] [%clk 0:01:13] } 4. dxc5 { [%eval -0.16] [%clk 0:01:30] } e5 { [%eval 0.00] [%clk 0:01:28] } 5. Nf3 { [%eval -0.08] [%clk 0:01:45] } Nc6 { [%eval 0.00] [%clk 0:01:42] } 6. b4 { [%eval 0.00] [%clk 0:01:59] } a5 { [%eval 1.41] [%clk 0:01:56] } 7. b5 { [%eval 1.37] [%clk 0:02:14] } Na7 { [%eval 2.19] [%clk 0:02:10] } 8. Ba3 { [%eval 2.05] [%clk 0:02:29] } Bg4 { [%eval 2.46] [%clk 0:02:24] } 9. b6 { [%eval 2.56] [%clk 0:02:44] } Nc6 { [%eval 2.42] [%clk 0:02:39] } 10. Nb5 { [%eval 1.86] [%clk 0:02:59] } Rc8 { [%eval 1.57] [%clk 0:02:53] } 11. h3 { [%eval 1.63] [%clk 0:03:14] } Be6 { [%eval 1.84] [%clk 0:03:07] } 12. Ng5 { [%eval 1.39] [%clk 0:03:29] } Bf5 { [%eval 1.56] [%clk 0:03:21] } 13. g4 { [%eval 1.26] [%clk 0:03:44] } Bg6 { [%eval 1.18] [%clk 0:03:35] } 14. c4 { [%eval 1.07] [%clk 0:03:59] } d4 { [%eval 1.14] [%clk 0:03:50] } 15. exd4 { [%eval -0.28] [%clk 0:04:14] } exd4 { [%eval 1.65] [%clk 0:04:04] } 16. Qe2+ { [%eval 1.88] [%clk 0:04:28] } Kd7 { [%eval 3.59] [%clk 0:04:18] } 17. Rd1 { [%eval 3.21] [%clk 0:04:43] } d3 { [%eval 4.59] [%clk 0:04:32] } 18. Nxf7 { [%eval 4.66] [%clk 0:04:58] } Qxb6 { [%eval 7.69] [%clk 0:04:46] } 19. Rxd3+ { [%eval 6.83] [%clk 0:05:13] } Bxd3 { [%eval 7.60] [%clk 0:05:01] } 20. Qxd3+ { [%eval 6.68] [%clk 0:05:28] } Ke6 { [%eval #1] [%clk 0:05:15] } 21. Ng5+ { [%eval #1] [%clk 0:05:43] } Ke7 { [%eval #1] [%clk 0:05:29] } 22. Qf5 { [%eval 7.12] [%clk 0:05:58] } Re8 { [%eval #1] [%clk 0:05:43] } 23. Qe6+ { [%eval #1] [%clk 0:06:13] } Kd8 { [%eval #1] [%clk 0:05:57] } 24. Nf7# { [%clk 0:06:13] } 1-0

[Event "Rated Rapid game"]
[Site "https://lichess.org/Gm8i6jzT"]
[White "ChessFishIO-Noob"]
[Black "BattleBornThe1st"]
[Result "0-1"]
[WhiteElo "1548"]
[BlackElo "1538"]
[TimeControl "420+2"]

1. e4 { [%eval 0.18] [%clk 0:07:00] } e6 { [%eval 0.22] [%clk 0:07:00] } 2. c4 { [%eval -0.13] [%clk 0:07:02] } d5 { [%eval -0.04] [%clk 0:07:02] } 3. cxd5 { [%eval -0.09] [%clk 0:07:03] } exd5 { [%eval 0.00] [%clk 0:07:04] } 4. exd5 { [%eval -0.04] [%clk 0:07:05] } Bd6 { [%eval 0.24] [%clk 0:07:06] } 5. Bb5+ { [%eval -0.16] [%clk 0:07:05] } Kf8 { [%eval 1.11] [%clk 0:07:08] } 6. Nc3 { [%eval 1.00] [%clk 0:07:06] } c6 { [%eval 1.53] [%clk 0:07:10] } 7. Ba4 { [%eval 0.80] [%clk 0:07:07] } h5 { [%eval 1.13] [%clk 0:07:12] } 8. d4 { [%eval 1.22] [%clk 0:07:08] } Nf6 { [%eval 1.64] [%clk 0:07:14] } 9. dxc6 { [%eval 1.71] [%clk 0:07:09] } Qe7+ { [%eval 2.68] [%clk 0:07:16] } 10. Nge2 { [%eval 2.71] [%clk 0:07:09] } h4 { [%eval 2.62] [%clk 0:07:18] } 11. cxb7 { [%eval 0.71] [%clk 0:07:10] } Qxb7 { [%eval 2.29] [%clk 0:07:20] } 12. O-O { [%eval -0.37] [%clk 0:07:11] } h3 { [%eval -0.91] [%clk 0:07:22] } 13. gxh3 { [%eval #-1] [%clk 0:07:12] } Bxh3 { [%eval -3.71] [%clk 0:07:24] } 14. Re1 { [%eval #-1] [%clk 0:07:13] } Qg2# { [%eval #1] [%clk 0:07:24] } 0-1""",
    },
    'human2500': {
        "label": 'Strong 2500+ Human (1 game)',
        "short_description": 'tramador (2731 Elo) — razor-sharp accuracy on critical turns, yet varied natural clock habits.',
        "target_username": 'tramador',
        "expected_tier": 'Cleared',
        "pgn": """[Event "Rated Bullet game"]
[Site "https://lichess.org/ZNxvh7ZP"]
[White "tramador"]
[Black "ZURAAZMAI"]
[Result "1/2-1/2"]
[WhiteElo "2731"]
[BlackElo "2805"]
[TimeControl "60+0"]

1. Nf3 { [%eval 0.10] [%clk 0:01:00] } g6 { [%eval 0.38] [%clk 0:01:00] } 2. e3 { [%eval 0.20] [%clk 0:01:00] } Bg7 { [%eval 0.30] [%clk 0:00:59] } 3. d4 { [%eval 0.21] [%clk 0:01:00] } d6 { [%eval 0.26] [%clk 0:00:59] } 4. Be2 { [%eval 0.23] [%clk 0:01:00] } Nc6 { [%eval 0.42] [%clk 0:00:59] } 5. O-O { [%eval 0.38] [%clk 0:01:00] } e5 { [%eval 0.38] [%clk 0:00:58] } 6. b3 { [%eval -0.19] [%clk 0:01:00] } exd4 { [%eval 0.18] [%clk 0:00:56] } 7. Nxd4 { [%eval -0.16] [%clk 0:00:59] } Nxd4 { [%eval -0.14] [%clk 0:00:56] } 8. exd4 { [%eval -0.13] [%clk 0:00:59] } Ne7 { [%eval -0.12] [%clk 0:00:55] } 9. Bb2 { [%eval -0.25] [%clk 0:00:59] } O-O { [%eval -0.14] [%clk 0:00:54] } 10. Nd2 { [%eval -0.16] [%clk 0:00:59] } c5 { [%eval -0.17] [%clk 0:00:53] } 11. Nf3 { [%eval -0.21] [%clk 0:00:58] } Nc6 { [%eval -0.22] [%clk 0:00:52] } 12. Rc1 { [%eval -0.25] [%clk 0:00:57] } Bg4 { [%eval -0.13] [%clk 0:00:51] } 13. c3 { [%eval -0.20] [%clk 0:00:54] } Bxf3 { [%eval 0.04] [%clk 0:00:50] } 14. Bxf3 { [%eval 0.07] [%clk 0:00:54] } cxd4 { [%eval 0.09] [%clk 0:00:49] } 15. cxd4 { [%eval 0.06] [%clk 0:00:52] } Qb6 { [%eval 0.15] [%clk 0:00:48] } 16. Bxc6 { [%eval -0.08] [%clk 0:00:49] } bxc6 { [%eval -0.13] [%clk 0:00:47] } 17. Qf3 { [%eval -0.08] [%clk 0:00:48] } d5 { [%eval -0.11] [%clk 0:00:46] } 18. Rc2 { [%eval -0.28] [%clk 0:00:46] } Rfe8 { [%eval -0.34] [%clk 0:00:45] } 19. Rfc1 { [%eval -0.50] [%clk 0:00:45] } Re6 { [%eval -0.51] [%clk 0:00:45] } 20. Qd3 { [%eval -0.49] [%clk 0:00:42] } Rae8 { [%eval -0.53] [%clk 0:00:44] } 21. g3 { [%eval -0.51] [%clk 0:00:42] } h5 { [%eval -0.56] [%clk 0:00:41] } 22. h4 { [%eval -0.66] [%clk 0:00:41] } Bh6 { [%eval -0.38] [%clk 0:00:38] } 23. Rd1 { [%eval -0.30] [%clk 0:00:40] } Qa5 { [%eval -0.03] [%clk 0:00:36] } 24. a4 { [%eval -0.04] [%clk 0:00:38] } Re1+ { [%eval 0.00] [%clk 0:00:35] } 25. Kg2 { [%eval 0.00] [%clk 0:00:36] } Rxd1 { [%eval 0.00] [%clk 0:00:34] } 26. Qxd1 { [%eval 0.06] [%clk 0:00:36] } Re1 { [%eval 0.00] [%clk 0:00:33] } 27. Qf3 { [%eval -2.35] [%clk 0:00:31] } Qd8 { [%eval 1.53] [%clk 0:00:32] } 28. Rxc6 { [%eval 1.49] [%clk 0:00:30] } Qe8 { [%eval 3.81] [%clk 0:00:31] } 29. Rc7 { [%eval 4.17] [%clk 0:00:29] } Re2 { [%eval 3.62] [%clk 0:00:29] } 30. Rxf7 { [%eval -0.41] [%clk 0:00:26] } Rxb2 { [%eval -0.45] [%clk 0:00:27] } 31. Rxa7 { [%eval 0.00] [%clk 0:00:25] } Be3 { [%eval 8.19] [%clk 0:00:25] } 32. Qxd5+ { [%eval 8.20] [%clk 0:00:24] } Kh8 { [%eval 8.19] [%clk 0:00:24] } 33. Ra8 { [%eval 8.18] [%clk 0:00:22] } Rxf2+ { [%eval 8.32] [%clk 0:00:22] } 34. Kh3 { [%eval 8.24] [%clk 0:00:22] } Rf8 { [%eval 9.64] [%clk 0:00:21] } 35. Rxe8 { [%eval 9.27] [%clk 0:00:20] } Rxe8 { [%eval 8.24] [%clk 0:00:21] } 36. Qf7 { [%eval 8.75] [%clk 0:00:18] } Re4 { [%eval 8.85] [%clk 0:00:20] } 37. Qxg6 { [%eval 8.67] [%clk 0:00:17] } Rxd4 { [%eval 8.53] [%clk 0:00:18] } 38. Qe8+ { [%eval 8.49] [%clk 0:00:14] } Kg7 { [%eval 9.39] [%clk 0:00:17] } 39. Qxe3 { [%eval 9.28] [%clk 0:00:14] } Rd7 { [%eval 9.54] [%clk 0:00:16] } 40. Qe5+ { [%eval 9.00] [%clk 0:00:13] } Kf7 { [%eval 9.02] [%clk 0:00:15] } 41. Qxh5+ { [%eval 17.12] [%clk 0:00:13] } Ke7 { [%eval 17.12] [%clk 0:00:15] } 42. Qh7+ { [%eval 9.67] [%clk 0:00:12] } Kd6 { [%eval 12.92] [%clk 0:00:15] } 43. Qxd7+ { [%eval 10.64] [%clk 0:00:12] } Kxd7 { [%eval 31.40] [%clk 0:00:14] } 44. h5 { [%eval 63.55] [%clk 0:00:12] } Kc6 { [%eval 30.16] [%clk 0:00:14] } 45. h6 { [%eval 11.83] [%clk 0:00:12] } Kd6 { [%eval 14.23] [%clk 0:00:14] } 46. h7 { [%eval #1] [%clk 0:00:12] } Kc5 { [%eval #1] [%clk 0:00:13] } 47. h8=Q { [%eval #1] [%clk 0:00:12] } Kb4 { [%eval #1] [%clk 0:00:13] } 48. Qb2 { [%eval #1] [%clk 0:00:10] } 1/2-1/2""",
    },
    'borderline': {
        "label": 'Borderline Single Game (1 game)',
        "short_description": 'Kelthanishka (2076 Elo) — mixed signals from a single bullet game; illustrates why N=3–10 games matter.',
        "target_username": 'Kelthanishka',
        "expected_tier": 'Borderline (Needs More Games)',
        "pgn": """[Event "Rated Bullet game"]
[Site "https://lichess.org/mJthqzSH"]
[White "Kelthanishka"]
[Black "CecilyMoyo"]
[Result "0-1"]
[WhiteElo "2076"]
[BlackElo "1920"]
[TimeControl "60+0"]

1. d4 { [%eval 0.15] [%clk 0:01:00] } Nf6 { [%eval 0.15] [%clk 0:01:00] } 2. c4 { [%eval 0.16] [%clk 0:01:00] } d6 { [%eval 0.47] [%clk 0:01:00] } 3. Nf3 { [%eval 0.50] [%clk 0:00:59] } g6 { [%eval 0.40] [%clk 0:01:00] } 4. Nc3 { [%eval 0.44] [%clk 0:00:58] } Nbd7 { [%eval 0.63] [%clk 0:01:00] } 5. e4 { [%eval 0.66] [%clk 0:00:58] } Bg7 { [%eval 0.65] [%clk 0:01:00] } 6. Bd3 { [%eval 0.50] [%clk 0:00:57] } O-O { [%eval 0.50] [%clk 0:01:00] } 7. Be3 { [%eval 0.14] [%clk 0:00:57] } a6 { [%eval 0.48] [%clk 0:01:00] } 8. Qb3 { [%eval -0.69] [%clk 0:00:56] } Rb8 { [%eval 0.42] [%clk 0:00:59] } 9. Qd1 { [%eval -0.29] [%clk 0:00:55] } c6 { [%eval 0.41] [%clk 0:00:59] } 10. d5 { [%eval -0.40] [%clk 0:00:55] } cxd5 { [%eval -0.34] [%clk 0:00:58] } 11. exd5 { [%eval -0.35] [%clk 0:00:54] } Nc5 { [%eval -0.36] [%clk 0:00:57] } 12. Bxc5 { [%eval -0.75] [%clk 0:00:54] } dxc5 { [%eval -0.81] [%clk 0:00:56] } 13. Qc2 { [%eval -1.34] [%clk 0:00:53] } b5 { [%eval -1.34] [%clk 0:00:54] } 14. cxb5 { [%eval -2.76] [%clk 0:00:52] } axb5 { [%eval -2.73] [%clk 0:00:54] } 15. Qe2 { [%eval -3.79] [%clk 0:00:52] } c4 { [%eval -3.66] [%clk 0:00:53] } 16. Bxc4 { [%eval -5.10] [%clk 0:00:51] } bxc4 { [%eval -5.22] [%clk 0:00:52] } 17. Qxc4 { [%eval -5.42] [%clk 0:00:51] } Rxb2 { [%eval -5.24] [%clk 0:00:51] } 18. Rc1 { [%eval -6.32] [%clk 0:00:50] } Qa5 { [%eval -5.33] [%clk 0:00:46] } 19. d6 { [%eval -6.86] [%clk 0:00:49] } exd6 { [%eval -5.84] [%clk 0:00:41] } 20. h4 { [%eval -7.99] [%clk 0:00:49] } Ba6 { [%eval -7.96] [%clk 0:00:40] } 21. Qc6 { [%eval -10.89] [%clk 0:00:48] } Re8+ { [%eval -8.07] [%clk 0:00:34] } 22. Kd1 { [%eval -8.15] [%clk 0:00:47] } Rc8 { [%eval -7.58] [%clk 0:00:26] } 23. Qxd6 { [%eval #-1] [%clk 0:00:47] } Rd8 { [%eval #-1] [%clk 0:00:24] } 24. Qd2 { [%eval #-1] [%clk 0:00:46] } Rdxd2+ { [%eval #-1] [%clk 0:00:23] } 25. Nxd2 { [%eval #-1] [%clk 0:00:46] } Nd5 { [%eval #-1] [%clk 0:00:20] } 26. Rh2 { [%eval #-1] [%clk 0:00:45] } Nxc3+ { [%eval #-1] [%clk 0:00:19] } 27. Rxc3 { [%eval #-1] [%clk 0:00:44] } Qxc3 { [%eval #-1] [%clk 0:00:18] } 28. Ne4 { [%eval #-1] [%clk 0:00:44] } Qc2+ { [%eval #-1] [%clk 0:00:15] } 29. Ke1 { [%eval #-1] [%clk 0:00:43] } Qe2# { [%clk 0:00:14] } 0-1""",
    },
}
