"""Deterministic plain-English explainer and board SVG renderer for v2.5 outputs.

Translates the detector's three signals (Clock & Pacing, Accuracy vs. Rating Peers,
and Maia Human-vs-Engine Divergence) into clear, specific feedback written for an
average chess player — no statistical jargon by default.
"""

from __future__ import annotations

from typing import Any

import chess
import chess.svg
import numpy as np


def _is_finite(val: Any) -> bool:
    try:
        return val is not None and bool(np.isfinite(float(val)))
    except (TypeError, ValueError):
        return False


def _band_label(band: str) -> str:
    """Format canonical Elo-band keys nicely for chess players."""
    mapping = {
        "<1500": "under-1500",
        "1500-2000": "1500–2000",
        "2000-2500": "2000–2500",
        "2500+": "2500+",
    }
    return mapping.get(str(band), "similarly rated")


def determine_verdict(
    n_games_used: int,
    single_game_score: float,
    account_prob: float,
    bundle: dict[str, Any],
) -> tuple[str, float, float]:
    """Map raw calibrated score(s) into a 3-tier player-friendly verdict.

    - Single game (N = 1): uses the frozen validation-tuned single-game cutoff
      (0.5934). Scores between 0.30 and 0.5934 become Borderline because one game
      can easily look unusual by chance.
    - Multi-game (N >= 2): uses the damped Bayesian account rollup thresholds
      (0.3780 for N >= 3, interpolated slightly for N = 2).
    """
    if int(n_games_used) <= 1:
        thr = float(bundle["single_game_threshold"])
        score = float(single_game_score)
        if score >= thr:
            return "Flagged", thr, score
        if score >= 0.30:
            return "Borderline (Needs More Games)", thr, score
        return "Cleared", thr, score

    rollup_thrs: dict[int, float] = {int(k): float(v) for k, v in bundle["account_rollup_thresholds"].items()}
    if int(n_games_used) >= 3:
        thr = rollup_thrs.get(10, rollup_thrs.get(3, 0.3780))
    else:
        # Interpolate cleanly between N=1 and N=3 thresholds for N=2 lookups.
        thr_1 = rollup_thrs.get(1, 0.3935)
        thr_3 = rollup_thrs.get(3, 0.3780)
        thr = 0.5 * (thr_1 + thr_3)

    score = float(account_prob)
    if score >= thr:
        return "Flagged", thr, score
    if score >= 0.20:
        return "Borderline (Needs More Games)", thr, score
    return "Cleared", thr, score


def render_move_board_svg(
    fen_before: str,
    move_uci: str,
    orientation_white: bool = True,
    size: int = 360,
) -> str:
    """Render an SVG board position after playing ``move_uci`` with highlight + arrow.

    Note: ``chess==2.1.0`` does not expose ``chess.svg.Arrow``, so we pass
    ``(from_square, to_square)`` tuples directly to ``arrows=[...]``.
    """
    board = chess.Board(fen_before)
    move = chess.Move.from_uci(move_uci)
    if move not in board.legal_moves:
        raise ValueError(f"Illegal move {move_uci!r} for FEN {fen_before!r}.")
    board.push(move)

    return chess.svg.board(
        board,
        orientation=chess.WHITE if orientation_white else chess.BLACK,
        lastmove=move,
        arrows=[(move.from_square, move.to_square)],
        size=int(size),
    )


def _out_of_10_phrase(frac: float) -> str:
    """Convert a 0..1 fraction into a crisp human phrase like 'nearly 9 out of 10'."""
    if not _is_finite(frac):
        return "most"
    pct = max(0.0, min(1.0, float(frac))) * 100.0
    if pct >= 85:
        return "nearly 9 out of 10" if pct < 93 else "more than 9 out of 10"
    if pct >= 70:
        return "about 3 out of 4"
    if pct >= 45:
        return f"around {round(pct / 10)} out of 10"
    return f"{round(pct)}% of"


def _build_clock_signal(
    metrics: dict[str, Any],
    band: str,
    timing_ref: dict[str, dict[str, float]],
    inv_stats: dict[str, dict[str, dict[str, float]]],
) -> tuple[dict[str, Any], str]:
    """Translate Signal 1 (Clock & Pacing + Inverse-Complexity) into plain English."""
    band_txt = _band_label(band)
    b_tref = timing_ref.get(band, timing_ref.get("__global__", {}))
    b_inv = inv_stats.get(band, {})

    entropy = float(metrics.get("think_time_entropy", np.nan))
    ref_entropy = float(b_tref.get("think_time_entropy", 2.3))
    frac_u1 = float(metrics.get("frac_moves_under_1s", np.nan))
    ref_u1 = float(b_tref.get("frac_moves_under_1s", 0.05))
    sharp_fast = float(metrics.get("frac_sharp_crit_under_2s", np.nan))
    ref_sharp_fast = float(b_inv.get("frac_sharp_crit_under_2s", {}).get("median", 0.2))
    sharp_z = float(metrics.get("frac_sharp_crit_under_2s_z", np.nan))
    median_tt = float(metrics.get("think_time_median", np.nan))
    ref_tt = float(b_tref.get("think_time_median", 3.0))

    # Build an intuitive 0..100 engine-likeness gauge (higher = more mechanical/robotic).
    gauge = 20.0
    if _is_finite(entropy) and _is_finite(ref_entropy) and ref_entropy > 0:
        # Much lower variety than Elo peers raises gauge sharply.
        variety_gap = max(0.0, (ref_entropy - entropy) / ref_entropy)
        gauge += 55.0 * min(1.0, variety_gap / 0.75)
    if _is_finite(frac_u1) and _is_finite(ref_u1):
        excess_u1 = max(0.0, frac_u1 - ref_u1)
        gauge += 25.0 * min(1.0, excess_u1 / 0.65)
    if _is_finite(sharp_z):
        gauge += 15.0 * min(1.0, max(0.0, sharp_z) / 2.5)
    gauge_pct = int(round(max(5.0, min(98.0, gauge))))

    # Determine badge, severity, and tailored explanation clause.
    is_flat_fast = (
        (_is_finite(entropy) and entropy < 1.0)
        or (_is_finite(frac_u1) and _is_finite(ref_u1) and frac_u1 >= max(0.55, ref_u1 + 0.40))
    )
    is_watch = (
        not is_flat_fast
        and (
            (_is_finite(entropy) and _is_finite(ref_entropy) and entropy < ref_entropy - 0.55)
            or (_is_finite(sharp_z) and sharp_z >= 1.25)
        )
    )

    if is_flat_fast:
        badge = "Mechanical"
        severity = "high"
        fast_phrase = _out_of_10_phrase(frac_u1) if _is_finite(frac_u1) else "most"
        if _is_finite(sharp_fast) and sharp_fast >= 0.75:
            clause = (
                f"Pacing stayed flat and mechanical — {fast_phrase} moves took under 1 second, "
                "even on sharp tactical turns"
            )
        else:
            clause = (
                f"Pacing stayed unusually flat and mechanical — {fast_phrase} moves took under "
                f"1 second (typical {band_txt} humans play about {round(ref_u1 * 100)}% that fast)"
            )
        summary = (
            f"Move times barely varied compared to typical {band_txt} players, "
            "pointing to automated or fixed-speed thinking."
        )
    elif is_watch:
        badge = "Somewhat Uniform"
        severity = "medium"
        clause = (
            f"Clock rhythm was narrower than usual for a {band_txt} player, "
            "with less slowdown on tricky positions than peers normally show"
        )
        summary = (
            f"Thinking times were a bit flatter than average for {band_txt} humans, "
            "though not clearly robotic on their own."
        )
    else:
        badge = "Natural"
        severity = "low"
        if _is_finite(sharp_fast) and sharp_fast < max(0.55, ref_sharp_fast + 0.2):
            clause = (
                f"clock habits stayed varied and natural for a {band_txt} player, "
                "taking extra time on harder turns"
            )
        else:
            clause = f"clock habits stayed varied and natural for a {band_txt} player"
        summary = (
            f"Move times changed naturally with the game situation, matching typical {band_txt} human pacing."
        )

    player_parts = []
    if _is_finite(frac_u1):
        player_parts.append(f"{round(frac_u1 * 100)}% under 1s")
    if _is_finite(median_tt):
        player_parts.append(f"{median_tt:.1f}s typical move")
    if _is_finite(sharp_fast):
        player_parts.append(f"{round(sharp_fast * 100)}% of sharp turns <2s")

    peer_parts = [f"{round(ref_u1 * 100)}% under 1s"]
    if _is_finite(ref_tt):
        peer_parts.append(f"{ref_tt:.1f}s typical move")
    if _is_finite(ref_sharp_fast):
        peer_parts.append(f"{round(ref_sharp_fast * 100)}% of sharp turns <2s")

    card = {
        "key": "clock",
        "title": "Clock & Pacing Habits",
        "badge": badge,
        "severity": severity,
        "gauge_pct": gauge_pct,
        "player_metric_label": " · ".join(player_parts) if player_parts else "Not enough clock data",
        "peer_metric_label": f"Typical {band_txt} human: " + " · ".join(peer_parts),
        "summary": summary,
    }
    return card, clause


def _build_accuracy_signal(
    metrics: dict[str, Any],
    band: str,
    ipr_stats: dict[str, dict[str, dict[str, float]]],
    is_limited_eval: bool = False,
) -> tuple[dict[str, Any], str]:
    """Translate Signal 2 (Elo-Normalized Accuracy / IPR) into plain English in pawns."""
    if is_limited_eval and not _is_finite(metrics.get("crit_cpl_mean", np.nan)) and not _is_finite(metrics.get("cpl_mean", np.nan)):
        card = {
            "key": "accuracy",
            "title": "Accuracy vs. Rating Peers",
            "badge": "No Computer Eval",
            "severity": "neutral",
            "gauge_pct": 0,
            "player_metric_label": "Not available without computer analysis",
            "peer_metric_label": "Add computer evals (or enable local Stockfish) for full accuracy checks",
            "summary": (
                "These games do not include computer evaluations, so move accuracy could not be checked."
            ),
        }
        clause = "move accuracy was skipped because these games have no computer evaluations"
        return card, clause

    band_txt = _band_label(band)
    b_ipr = ipr_stats.get(band, {})
    crit_cpl = float(metrics.get("crit_cpl_mean", np.nan))
    crit_z = float(metrics.get("crit_cpl_mean_z", np.nan))
    overall_cpl = float(metrics.get("cpl_mean", np.nan))
    peer_crit_cpl = float(b_ipr.get("crit_cpl_mean", {}).get("mean", np.nan))
    peer_overall_cpl = float(b_ipr.get("cpl_mean", {}).get("mean", np.nan))
    crit_exact = float(metrics.get("crit_frac_cpl_le_10", np.nan))
    peer_exact = float(b_ipr.get("crit_frac_cpl_le_10", {}).get("mean", np.nan))

    # Convert centipawns -> pawns for chess-player intuition.
    crit_pawns = crit_cpl / 100.0 if _is_finite(crit_cpl) else float("nan")
    peer_crit_pawns = peer_crit_cpl / 100.0 if _is_finite(peer_crit_cpl) else float("nan")
    overall_pawns = overall_cpl / 100.0 if _is_finite(overall_cpl) else float("nan")
    peer_overall_pawns = peer_overall_cpl / 100.0 if _is_finite(peer_overall_cpl) else float("nan")

    # Negative crit_z means LOWER loss (STRONGER accuracy) than Elo peers.
    if _is_finite(crit_z):
        # Gauge climbs when accuracy is sharply stronger than rating peers.
        gauge_pct = int(round(max(8.0, min(95.0, 28.0 + (-crit_z) * 28.0))))
    else:
        gauge_pct = 25

    if _is_finite(crit_z) and crit_z <= -0.95:
        badge = "Well Above Peers"
        severity = "high" if crit_z <= -1.45 else "medium"
        clause = (
            f"accuracy on critical turns was unusually strong for a {band_txt} player "
            f"(~{crit_pawns:.2f} pawns lost on average vs. ~{peer_crit_pawns:.2f} for peers)"
        )
        summary = (
            f"Found far cleaner moves in tough positions than typical {band_txt} humans "
            "— strong on its own, though strong players can also hit this in a single game."
        )
    elif _is_finite(crit_z) and crit_z <= -0.45:
        badge = "Strong for Rating"
        severity = "medium"
        clause = (
            f"strong accuracy for a {band_txt} game "
            f"(~{crit_pawns:.2f} pawns lost on critical turns vs. ~{peer_crit_pawns:.2f} for peers)"
        )
        summary = (
            f"Played cleaner than the average {band_txt} player on tense moves, "
            "which is normal for an in-form human but worth checking alongside the clock."
        )
    elif _is_finite(crit_pawns):
        badge = "Typical for Rating"
        severity = "low"
        clause = (
            f"move accuracy on tough positions stayed right around typical {band_txt} play "
            f"(~{crit_pawns:.2f} pawns lost vs. ~{peer_crit_pawns:.2f} for peers)"
        )
        summary = (
            f"Average error size on critical turns lined up with normal {band_txt} human games."
        )
    else:
        badge = "Limited Data"
        severity = "neutral"
        clause = "there were too few balanced critical turns to judge accuracy firmly"
        summary = "Most moves occurred in already-decided or opening positions."

    player_parts = []
    if _is_finite(crit_pawns):
        player_parts.append(f"{crit_pawns:.2f} pawns lost/critical move")
    elif _is_finite(overall_pawns):
        player_parts.append(f"{overall_pawns:.2f} pawns lost/move")
    if _is_finite(crit_exact):
        player_parts.append(f"{round(crit_exact * 100)}% near-best")

    peer_parts = []
    if _is_finite(peer_crit_pawns):
        peer_parts.append(f"{peer_crit_pawns:.2f} pawns lost/critical move")
    elif _is_finite(peer_overall_pawns):
        peer_parts.append(f"{peer_overall_pawns:.2f} pawns lost/move")
    if _is_finite(peer_exact):
        peer_parts.append(f"{round(peer_exact * 100)}% near-best")

    card = {
        "key": "accuracy",
        "title": "Accuracy vs. Rating Peers",
        "badge": badge,
        "severity": severity,
        "gauge_pct": gauge_pct,
        "player_metric_label": " · ".join(player_parts) if player_parts else "Not enough game evaluation data",
        "peer_metric_label": f"Typical {band_txt} human: " + (" · ".join(peer_parts) if peer_parts else "n/a"),
        "summary": summary,
    }
    return card, clause


def _build_maia_signal(
    metrics: dict[str, Any],
    maia_status: dict[str, Any],
    is_limited_eval: bool = False,
) -> tuple[dict[str, Any], str]:
    """Translate Signal 3 (Maia Human-vs-Engine Divergence) into plain English."""
    maia_prob = float(metrics.get("maia_mean_prob", np.nan))
    inhuman_rate = float(metrics.get("maia_inhuman_rate", np.nan))
    inhuman_cnt = int(round(float(metrics.get("maia_inhuman_count", 0.0))))
    n_scored = int(metrics.get("n_maia_scored", 0))

    if is_limited_eval and n_scored == 0:
        card = {
            "key": "maia",
            "title": "Human-Like vs. Engine-Like Choices",
            "badge": "Needs Computer Eval",
            "severity": "neutral",
            "gauge_pct": 0,
            "player_metric_label": "Skipped (no computer analysis in games)",
            "peer_metric_label": "Compares top turning-point moves once computer evals are present",
            "summary": (
                "Maia compares the sharpest turning points in a game, so it is skipped when "
                "games only contain clock timestamps."
            ),
        }
        clause = "human-move comparison (Maia) was skipped because computer evaluations were missing"
        return card, clause

    if not maia_status.get("available", False) or n_scored == 0 or not _is_finite(maia_prob):
        card = {
            "key": "maia",
            "title": "Human-Like vs. Engine-Like Choices",
            "badge": "Unavailable offline",
            "severity": "neutral",
            "gauge_pct": 0,
            "player_metric_label": "Maia comparison unavailable",
            "peer_metric_label": "Uses clock habits + rating-adjusted accuracy instead",
            "summary": (
                "Maia human-move comparison is currently unavailable offline (or this sample had "
                "no balanced critical moves to score). Scoring continues cleanly with the first two signals."
            ),
        }
        clause = "human-move comparison (Maia) was unavailable offline for this run"
        return card, clause

    # Higher gauge = less human-like choices on sharp turning points.
    prob_factor = max(0.0, min(1.0, (0.30 - maia_prob) / 0.25))
    inhuman_factor = max(0.0, min(1.0, inhuman_rate / 0.50)) if _is_finite(inhuman_rate) else 0.0
    gauge_pct = int(round(max(8.0, min(95.0, 15.0 + 50.0 * prob_factor + 35.0 * inhuman_factor))))

    if (inhuman_cnt >= 2 and inhuman_rate >= 0.25) or (maia_prob < 0.08 and inhuman_cnt >= 1):
        badge = "Engine-Like"
        severity = "high"
        verb = "was" if inhuman_cnt == 1 else "were"
        clause = (
            f"key turning-point moves looked rarely chosen by humans "
            f"({inhuman_cnt} of {n_scored} sharp moves {verb} accurate yet under 10% human-likely)"
        )
        summary = (
            "Several precise choices on sharp turns were moves human peers almost never pick, "
            "a classic engine-style pattern."
        )
    elif inhuman_cnt >= 1 or maia_prob < 0.12:
        badge = "Some Rare Finds"
        severity = "medium"
        clause = (
            f"a few sharp moves were unusual finds that humans rarely pick "
            f"({inhuman_cnt} of {n_scored} scored turns)"
        )
        summary = (
            "A mix of natural human moves and uncommon engine-accurate choices on critical turns."
        )
    else:
        badge = "Human-Like"
        severity = "low"
        clause = "critical move choices looked natural for human players at this rating"
        summary = (
            "Even on the sharpest turning points, the played moves matched instincts human players commonly trust."
        )

    card = {
        "key": "maia",
        "title": "Human-Like vs. Engine-Like Choices",
        "badge": badge,
        "severity": severity,
        "gauge_pct": gauge_pct,
        "player_metric_label": (
            f"{round(maia_prob * 100)}% average human likelihood · "
            f"{inhuman_cnt}/{n_scored} engine-only finds"
        ),
        "peer_metric_label": "Flagged pattern: accurate sharp moves humans pick <10% of the time",
        "summary": summary,
    }
    return card, clause


def _build_dynamic_explanation(
    verdict: str,
    n_games: int,
    band: str,
    clock_card: dict[str, Any],
    acc_card: dict[str, Any],
    maia_card: dict[str, Any],
    clock_clause: str,
    acc_clause: str,
    maia_clause: str,
) -> str:
    """Compose a specific, player-tailored verdict explanation (never a static banner)."""
    scope = "across these games" if n_games > 1 else "in this game"
    band_txt = _band_label(band)

    if verdict == "Flagged":
        sentences = [f"Flagged {scope}: {clock_clause}."]
        if acc_card["severity"] in ("high", "medium"):
            sentences.append(f"Additionally, {acc_clause}.")
        elif acc_card["severity"] == "low":
            sentences.append(f"That held even though {acc_clause}.")
        elif acc_card["severity"] == "neutral":
            sentences.append(f"Note: {acc_clause}.")
        if maia_card["severity"] in ("high", "medium"):
            sentences.append(f"On top of that, {maia_clause}.")
        elif maia_card["severity"] == "neutral" and acc_card["severity"] != "neutral":
            sentences.append(f"Note: {maia_clause}.")
        elif maia_card["severity"] == "neutral":
            sentences.append(f"Because of that, this is a limited clock-only screen.")
        if n_games == 1:
            sentences.append("Because this is a single game, treat it as a prompt to check 3–10 more games.")
        return " ".join(sentences)

    if verdict == "Borderline (Needs More Games)":
        unusual = []
        normal = []
        for card, clause in ((clock_card, clock_clause), (acc_card, acc_clause), (maia_card, maia_clause)):
            if card["severity"] in ("high", "medium"):
                unusual.append(clause)
            elif card["severity"] == "low":
                normal.append(clause)
        parts = [f"Borderline {scope} — mixed signals."]
        if unusual:
            parts.append(f"What stood out: {'; '.join(unusual)}.")
        if normal:
            parts.append(f"What looked human: {'; '.join(normal)}.")
        if maia_card["severity"] == "neutral":
            parts.append(f"Note: {maia_clause}.")
        parts.append("Analyze 3–10 rated games to separate one unusual game from a real pattern.")
        return " ".join(parts)

    if verdict == "Cleared" and acc_card["severity"] in ("high", "medium") and clock_card["severity"] != "high":
        tail = (
            f", and {maia_clause}"
            if maia_card["severity"] == "low"
            else f" (note: {maia_clause})"
            if maia_card["severity"] == "neutral"
            else ""
        )
        cap_acc = acc_clause[0].upper() + acc_clause[1:]
        low_clock = clock_clause[0].lower() + clock_clause[1:]
        return f"Cleared {scope}: {cap_acc}, but {low_clock}{tail}, so no flag was raised."

    if maia_card["severity"] == "low":
        return (
            f"Cleared {scope}: {clock_clause[0].upper() + clock_clause[1:]}, "
            f"{acc_clause}, and {maia_clause}."
        )
    return (
        f"Cleared {scope} for a {band_txt} player: "
        f"{clock_clause[0].upper() + clock_clause[1:]}, and {acc_clause}. "
        f"No flag was raised ({maia_clause})."
    )


def _format_move_caption(m: dict[str, Any], maia_available: bool) -> dict[str, str]:
    """Turn one standout turning-point move dict into concise chess-terms captions."""
    move_label = f"{m['move_no']}{m['side_dot']} {m['move_san']}"
    if m.get("is_sharp_critical"):
        tag = "Sharp tactical turn"
    elif m.get("is_critical"):
        tag = "Critical moment"
    elif _is_finite(m.get("cpl_cp")) and float(m["cpl_cp"]) >= 200.0:
        tag = "Major swing / blunder"
    else:
        tag = "Key turning point"

    if _is_finite(m.get("cpl_pawns")):
        cp_val = float(m["cpl_pawns"])
        if cp_val < 0.02:
            eval_drop_label = "0.00 pawns lost (engine's top choice)"
        elif cp_val >= 9.95:
            eval_drop_label = "Huge position swing / missed mate"
        else:
            eval_drop_label = f"{cp_val:.2f} pawns lost"
    else:
        eval_drop_label = "No computer analysis"

    think_time_label = f"{float(m['think_time_sec']):.1f}s think" if _is_finite(m.get("think_time_sec")) else "Clock n/a"

    mp = m.get("maia_prob", np.nan)
    top_san = m.get("maia_top_san")
    top_p = m.get("maia_top_prob", np.nan)
    if not _is_finite(m.get("eval_cp", np.nan)):
        maia_caption = "Clock-only move (no computer analysis)"
    elif not maia_available or not _is_finite(mp):
        maia_caption = "Maia unavailable offline"
    else:
        mp_pct = round(float(mp) * 100)
        if float(mp) < 0.10 and _is_finite(m.get("cpl_cp")) and float(m["cpl_cp"]) <= 10.0:
            extra = f" (humans preferred {top_san} at {round(float(top_p) * 100)}%)" if top_san and _is_finite(top_p) else ""
            maia_caption = f"Engine-only find — Maia rated this {mp_pct}% likely for humans{extra}"
        elif float(mp) >= 0.20:
            maia_caption = f"Natural human choice — Maia rated this {mp_pct}% likely"
        else:
            extra = f" (top human move: {top_san})" if top_san else ""
            maia_caption = f"Uncommon human choice — Maia rated this {mp_pct}% likely{extra}"

    full_caption = f"{move_label} · {tag} · {eval_drop_label} · {think_time_label} · {maia_caption}"
    return {
        "move_label": move_label,
        "tag": tag,
        "eval_drop_label": eval_drop_label,
        "think_time_label": think_time_label,
        "maia_caption": maia_caption,
        "full_caption": full_caption,
    }


def build_move_note(
    move: dict[str, Any],
    maia_available: bool = False,
    selected_player: str | None = None,
) -> str:
    """Build a friendly, jargon-free chess note for any clicked move on the board."""
    move_label = f"{move['move_no']}{move['side_dot']} {move['move_san']}"
    mover = str(move.get("player_username") or ("White" if move.get("is_white", True) else "Black"))
    side_word = "White" if move.get("is_white", True) else "Black"
    is_focus = bool(move.get("is_selected_player_move", False)) or (
        selected_player is not None and mover.lower() == str(selected_player).strip().lower()
    )
    who = f"{mover} ({side_word})" if not is_focus else f"{mover} ({side_word}, inspected player)"

    parts: list[str] = [f"{move_label} played by {who}."]

    # Describe think time naturally.
    tt = move.get("think_time_sec", np.nan)
    if _is_finite(tt):
        t_val = float(tt)
        if t_val < 1.0:
            parts.append(f"Instant move ({t_val:.1f}s on the clock).")
        elif t_val < 3.0:
            parts.append(f"Quick move ({t_val:.1f}s think).")
        else:
            parts.append(f"Took {t_val:.1f}s to decide.")
    else:
        parts.append("No clock time recorded for this move.")

    # Describe move quality in pawns (or note clearly when missing computer eval).
    cpl_pawns = move.get("cpl_pawns", np.nan)
    ply = int(move.get("ply", 0))
    if _is_finite(cpl_pawns):
        cp_v = float(cpl_pawns)
        if cp_v < 0.02:
            parts.append("Matches the engine's top choice (0.00 pawns lost).")
        elif cp_v <= 0.15:
            parts.append(f"Very accurate move (only {cp_v:.2f} pawns lost).")
        elif cp_v <= 0.60:
            parts.append(f"Solid playable move ({cp_v:.2f} pawns lost).")
        elif cp_v <= 1.99:
            parts.append(f"Inaccuracy or mistake ({cp_v:.2f} pawns lost).")
        else:
            parts.append(f"Major blunder ({cp_v:.2f} pawns lost).")

        if move.get("is_sharp_critical"):
            parts.append("This came at a sharp turning point where the game swung noticeably.")
        elif move.get("is_critical") and ply > 10:
            parts.append("Balanced critical moment where every tempo matters.")
        elif ply <= 10:
            parts.append("Opening move (excluded from the main pacing and accuracy screen).")
    else:
        if ply <= 10:
            parts.append("Opening move — no computer evaluation included.")
        else:
            parts.append("No computer evaluation for this move (clock-only view).")

    # Add human-likeness insight if Maia scored this exact move.
    mp = move.get("maia_prob", np.nan)
    if maia_available and _is_finite(mp) and _is_finite(move.get("eval_cp", np.nan)):
        mp_pct = round(float(mp) * 100)
        top_san = move.get("maia_top_san")
        top_p = move.get("maia_top_prob", np.nan)
        if float(mp) < 0.10 and _is_finite(move.get("cpl_cp")) and float(move["cpl_cp"]) <= 10.0:
            extra = (
                f" — humans at this level usually picked {top_san} ({round(float(top_p) * 100)}%)"
                if top_san and _is_finite(top_p)
                else ""
            )
            parts.append(
                f"Rare engine-only find: players at this rating choose it only ~{mp_pct}% of the time{extra}."
            )
        elif float(mp) >= 0.20:
            parts.append(f"Natural human instinct (~{mp_pct}% human likelihood).")
        else:
            extra = f" (most common human try: {top_san})" if top_san else ""
            parts.append(f"Less common human try (~{mp_pct}% likelihood){extra}.")

    return " ".join(parts)


def select_board_move_state(
    game_moves: list[dict[str, Any]],
    selected_ply: int | None = None,
    orientation_white: bool = True,
    board_size: int = 400,
    default_to_critical: bool = True,
    maia_available: bool = False,
    selected_player: str | None = None,
) -> dict[str, Any]:
    """Resolve the active move, render its highlighted SVG board, and return its note."""
    if not game_moves:
        return {
            "selected_ply": None,
            "selected_index": -1,
            "total_moves": 0,
            "prev_ply": None,
            "next_ply": None,
            "move": None,
            "move_label": "",
            "move_note": "No moves available to display.",
            "board_svg": "",
            "is_critical": False,
            "is_top_move": False,
        }

    chosen_idx: int | None = None
    if selected_ply is not None:
        for i, mv in enumerate(game_moves):
            if int(mv["ply"]) == int(selected_ply):
                chosen_idx = i
                break

    if chosen_idx is None and default_to_critical:
        for i, mv in enumerate(game_moves):
            if mv.get("is_top_move"):
                chosen_idx = i
                break
    if chosen_idx is None and default_to_critical:
        for i, mv in enumerate(game_moves):
            if mv.get("is_sharp_critical") or mv.get("is_critical"):
                chosen_idx = i
                break
    if chosen_idx is None:
        chosen_idx = 0

    active = game_moves[chosen_idx]
    svg = ""
    if active.get("fen_before") and active.get("move_uci"):
        try:
            svg = render_move_board_svg(
                fen_before=active["fen_before"],
                move_uci=active["move_uci"],
                orientation_white=orientation_white,
                size=board_size,
            )
        except ValueError:
            svg = ""

    note = active.get("move_note") or build_move_note(
        active,
        maia_available=maia_available,
        selected_player=selected_player,
    )
    prev_ply = int(game_moves[chosen_idx - 1]["ply"]) if chosen_idx > 0 else None
    next_ply = int(game_moves[chosen_idx + 1]["ply"]) if chosen_idx + 1 < len(game_moves) else None

    return {
        "selected_ply": int(active["ply"]),
        "selected_index": chosen_idx,
        "total_moves": len(game_moves),
        "prev_ply": prev_ply,
        "next_ply": next_ply,
        "move": active,
        "move_label": f"{active['move_no']}{active['side_dot']} {active['move_san']}",
        "move_note": note,
        "board_svg": svg,
        "is_critical": bool(active.get("is_critical", False)),
        "is_top_move": bool(active.get("is_top_move", False)),
    }


def build_plain_english_report(
    analysis_result: dict[str, Any],
    bundle: dict[str, Any],
    board_size: int = 360,
) -> dict[str, Any]:
    """Translate an ``analyze_pgn_text`` result into a UI- and CLI-ready plain-English report."""
    n_games = int(analysis_result["n_games_used"])
    band = str(analysis_result["primary_elo_band"])
    metrics = analysis_result["account_metrics"]
    maia_status = analysis_result["maia_status"]
    elo_mapping = analysis_result.get("elo_mapping") or {
        "source": "lichess",
        "is_out_of_distribution": False,
        "ood_badge": None,
        "raw_mean_elo": analysis_result.get("mean_elo"),
        "mapped_mean_elo": analysis_result.get("mean_elo"),
        "mean_offset_applied": 0.0,
        "raw_elo_band": band,
        "mapped_elo_band": band,
        "confidence_tier": "native_in_distribution",
        "near_band_boundary": False,
        "time_control_category": "default",
        "calibration_mode": "native",
        "has_eval_coverage": "full",
        "is_limited_eval": False,
        "limited_eval_badge": None,
        "stockfish_status": None,
    }
    is_limited_eval = bool(elo_mapping.get("is_limited_eval", False))
    is_ood = bool(elo_mapping.get("is_out_of_distribution", False))

    verdict, threshold_used, display_score = determine_verdict(
        n_games_used=n_games,
        single_game_score=float(analysis_result["single_game_score"]),
        account_prob=float(analysis_result["account_prob"]),
        bundle=bundle,
    )

    clock_card, clock_clause = _build_clock_signal(
        metrics=metrics,
        band=band,
        timing_ref=bundle["timing_reference"],
        inv_stats=bundle["inv_complexity_baseline_stats"],
    )
    acc_card, acc_clause = _build_accuracy_signal(
        metrics=metrics,
        band=band,
        ipr_stats=bundle["elo_band_baseline_stats"],
        is_limited_eval=is_limited_eval,
    )
    maia_card, maia_clause = _build_maia_signal(
        metrics=metrics,
        maia_status=maia_status,
        is_limited_eval=is_limited_eval,
    )

    explanation = _build_dynamic_explanation(
        verdict=verdict,
        n_games=n_games,
        band=band,
        clock_card=clock_card,
        acc_card=acc_card,
        maia_card=maia_card,
        clock_clause=clock_clause,
        acc_clause=acc_clause,
        maia_clause=maia_clause,
    )
    if is_ood:
        raw_e = elo_mapping.get("raw_mean_elo")
        map_e = elo_mapping.get("mapped_mean_elo")
        if _is_finite(raw_e) and _is_finite(map_e):
            explanation += (
                f" Note: Chess.com games are outside the Lichess training set — "
                f"the ~{round(float(raw_e))} Chess.com rating was translated to an estimated "
                f"~{round(float(map_e))} Lichess rating for peer comparison."
            )

    maia_available = bool(maia_status.get("available", False))
    player_name = str(analysis_result["selected_player"])
    top_moves_enriched: list[dict[str, Any]] = []
    for m in analysis_result.get("top_moves", []):
        captions = _format_move_caption(m, maia_available=maia_available)
        note = build_move_note(
            {**m, "player_username": player_name, "is_selected_player_move": True},
            maia_available=maia_available,
            selected_player=player_name,
        )
        svg_markup = ""
        if m.get("fen_before") and m.get("move_uci"):
            try:
                svg_markup = render_move_board_svg(
                    fen_before=m["fen_before"],
                    move_uci=m["move_uci"],
                    orientation_white=bool(m.get("is_white", True)),
                    size=board_size,
                )
            except ValueError:
                svg_markup = ""
        top_moves_enriched.append({**m, **captions, "move_note": note, "board_svg": svg_markup})

    # Attach plain-English move notes to every ply across analyzed games for the clickable board.
    raw_game_moves = analysis_result.get("game_moves_by_id") or {}
    game_moves_enriched: dict[str, list[dict[str, Any]]] = {}
    for gid, mv_list in raw_game_moves.items():
        game_moves_enriched[gid] = [
            {
                **mv,
                "move_label": f"{mv['move_no']}{mv['side_dot']} {mv['move_san']}",
                "move_note": build_move_note(
                    mv,
                    maia_available=maia_available,
                    selected_player=player_name,
                ),
            }
            for mv in mv_list
        ]

    technical_stats = {
        "verdict": verdict,
        "display_score": float(display_score),
        "threshold_used": float(threshold_used),
        "single_game_score": float(analysis_result["single_game_score"]),
        "account_prob": float(analysis_result["account_prob"]),
        "account_log_odds": float(analysis_result["account_log_odds"]),
        "prior_bot_rate": float(analysis_result["prior_bot_rate"]),
        "damping_alpha": float(analysis_result["damping_alpha"]),
        "n_games_used": n_games,
        "primary_elo_band": band,
        "think_time_entropy": metrics.get("think_time_entropy"),
        "think_time_lag1_autocorr": metrics.get("think_time_lag1_autocorr"),
        "complexity_time_corr": metrics.get("complexity_time_corr"),
        "frac_moves_under_1s": metrics.get("frac_moves_under_1s"),
        "frac_sharp_crit_under_2s_z": metrics.get("frac_sharp_crit_under_2s_z"),
        "trivial_vs_crit_time_ratio_z": metrics.get("trivial_vs_crit_time_ratio_z"),
        "cpl_mean_z": metrics.get("cpl_mean_z"),
        "crit_cpl_mean_z": metrics.get("crit_cpl_mean_z"),
        "crit_frac_cpl_le_10_z": metrics.get("crit_frac_cpl_le_10_z"),
        "maia_mean_prob": metrics.get("maia_mean_prob"),
        "maia_inhuman_count": metrics.get("maia_inhuman_count"),
        "maia_inhuman_rate": metrics.get("maia_inhuman_rate"),
        "n_maia_scored": metrics.get("n_maia_scored"),
        "maia_status_reason": maia_status.get("reason", maia_status.get("message", "")),
        "elo_mapping": elo_mapping,
    }

    return {
        "player": player_name,
        "available_players": analysis_result["available_players"],
        "elo_band": band,
        "elo_band_label": _band_label(band),
        "mean_elo": analysis_result.get("mean_elo"),
        "n_games_used": n_games,
        "verdict": verdict,
        "display_score": float(display_score),
        "threshold_used": float(threshold_used),
        "explanation": explanation,
        "signals": [clock_card, acc_card, maia_card],
        "per_game": analysis_result.get("per_game", []),
        "top_game_id": analysis_result.get("top_game_id", ""),
        "top_game_color": analysis_result.get("top_game_color", ""),
        "top_moves": top_moves_enriched,
        "game_moves_by_id": game_moves_enriched,
        "elo_mapping": elo_mapping,
        "maia_available": maia_available,
        "maia_message": maia_status.get("message", ""),
        "warnings": analysis_result.get("warnings", []),
        "technical_stats": technical_stats,
    }


def _fmt_stat(val: Any, fmt: str = ".3f") -> str:
    return f"{float(val):{fmt}}" if _is_finite(val) else "n/a"


def format_plain_english_cli(report: dict[str, Any], show_technical: bool = False) -> str:
    """Format a ``build_plain_english_report`` dict for terminal output."""
    elo_str = f"~{round(float(report['mean_elo']))} Elo" if _is_finite(report.get("mean_elo")) else report["elo_band_label"]
    n_g = int(report["n_games_used"])
    g_word = "game" if n_g == 1 else "games"

    elo_mapping = report.get("elo_mapping") or {}
    badge_parts = []
    if elo_mapping.get("ood_badge"):
        badge_parts.append(str(elo_mapping["ood_badge"]))
    if elo_mapping.get("limited_eval_badge"):
        badge_parts.append(str(elo_mapping["limited_eval_badge"]))

    lines = [
        "=" * 76,
        f"CHESS BOT DETECTOR (v2.5) | {report['player']} ({elo_str}, {n_g} {g_word})",
        "=" * 76,
        f"VERDICT: {report['verdict'].upper()}" + (f"  [{' | '.join(badge_parts)}]" if badge_parts else ""),
        "",
        report["explanation"],
    ]

    if report.get("warnings"):
        lines.append("")
        for w in report["warnings"]:
            lines.append(f"[Note] {w}")

    lines.extend(["", "3-Signal Chess Breakdown", "-" * 76])
    for sig in report["signals"]:
        lines.append(f"• {sig['title']}  [{sig['badge']}]  (intensity {sig['gauge_pct']}/100)")
        lines.append(f"    You  : {sig['player_metric_label']}")
        lines.append(f"    Peers: {sig['peer_metric_label']}")
        lines.append(f"    {sig['summary']}")

    if len(report.get("per_game", [])) > 1:
        lines.extend(["", "Per-Game Summary", "-" * 76])
        for g in report["per_game"]:
            crit_p = f"{g['crit_cpl_mean'] / 100.0:.2f}p" if _is_finite(g.get("crit_cpl_mean")) else "n/a"
            u1 = f"{round(g['frac_moves_under_1s'] * 100)}%" if _is_finite(g.get("frac_moves_under_1s")) else "n/a"
            mp = f"{round(g['maia_mean_prob'] * 100)}%" if _is_finite(g.get("maia_mean_prob")) else "n/a"
            lines.append(
                f"  {g['game_id']} ({g['color']:<5} vs {g['opponent']}): "
                f"score={g['bot_score']:.2f} | <1s={u1} | crit_loss={crit_p} | maia={mp}"
            )

    if report.get("top_moves"):
        lines.extend(
            [
                "",
                f"Top {len(report['top_moves'])} Standout Turning-Point Moves ({report['top_game_id']}, {report['top_game_color']})",
                "-" * 76,
            ]
        )
        for i, m in enumerate(report["top_moves"], start=1):
            lines.append(f"  {i}. {m['full_caption']}")

    if show_technical:
        t = report["technical_stats"]
        em = t.get("elo_mapping") or {}
        lines.extend(
            [
                "",
                "Technical Stats (z-scores / entropy / log-odds / Elo mapping)",
                "-" * 76,
                f"  Score vs. threshold : {_fmt_stat(t['display_score'], '.4f')} vs {_fmt_stat(t['threshold_used'], '.4f')}",
                f"  Rollup log-odds     : {_fmt_stat(t['account_log_odds'], '+.2f')} (alpha={t['damping_alpha']:.2f}, prior={t['prior_bot_rate']:.4f})",
                f"  Think-time entropy  : {_fmt_stat(t['think_time_entropy'], '.2f')} bits | lag-1={_fmt_stat(t['think_time_lag1_autocorr'], '.3f')} | rho={_fmt_stat(t['complexity_time_corr'], '.3f')}",
                f"  Sharp <2s z         : {_fmt_stat(t['frac_sharp_crit_under_2s_z'], '+.2f')} | trivial/crit ratio z={_fmt_stat(t['trivial_vs_crit_time_ratio_z'], '+.2f')}",
                f"  CPL mean z          : {_fmt_stat(t['cpl_mean_z'], '+.2f')} | crit CPL mean z={_fmt_stat(t['crit_cpl_mean_z'], '+.2f')} | crit exact z={_fmt_stat(t['crit_frac_cpl_le_10_z'], '+.2f')}",
                f"  Maia mean prob      : {_fmt_stat(t['maia_mean_prob'], '.3f')} | inhuman rate={_fmt_stat(t['maia_inhuman_rate'], '.3f')} ({int(round(t['maia_inhuman_count']))}/{int(t['n_maia_scored'])})",
                f"  Source / Elo mapping: source={em.get('source', 'n/a')} | raw={_fmt_stat(em.get('raw_mean_elo'), '.0f')} -> mapped={_fmt_stat(em.get('mapped_mean_elo'), '.0f')} (offset={_fmt_stat(em.get('mean_offset_applied'), '+.0f')}, band={em.get('mapped_elo_band', 'n/a')}, conf={em.get('confidence_tier', 'n/a')})",
            ]
        )

    lines.append("=" * 76)
    return "\n".join(lines)
