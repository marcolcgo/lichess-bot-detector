"""Chess BOT Detector (v2.5) — Chess-player-friendly Streamlit web app.

Run locally:
    streamlit run app.py

Deploys cleanly on Streamlit Community Cloud using the committed frozen bundle
``models/v25_ipr_detector.joblib`` and on-demand Maia ONNX weight caching.
"""

from __future__ import annotations

from html import escape
from typing import Any

import pandas as pd
import streamlit as st

from src.chesscom_client import (
    ChessComAPIError,
    enrich_pgn_with_stockfish,
    fetch_chesscom_games,
)
from src.elo_mapping import (
    HELD_OUT_SENSITIVITY_META,
    HELD_OUT_SENSITIVITY_SUMMARY,
)
from src.v25_explainer import (
    build_plain_english_report,
    select_board_move_state,
)
from src.v25_inference import (
    LichessAPIError,
    analyze_pgn_text,
    build_live_maia_scorer,
    fetch_lichess_games_pgn,
    load_v25_bundle,
)
from src.v25_samples import SAMPLE_DEMOS

st.set_page_config(
    page_title="Chess BOT Detector (v2.5)",
    page_icon="♟️",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Cached Resources & Polite API Fetchers
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading v2.5 detector & Maia human-move model...")
def load_runtime_resources() -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """Load the frozen v2.5 joblib bundle and initialize live Maia ONNX scoring once."""
    bundle = load_v25_bundle()
    maia_scorer, maia_status = build_live_maia_scorer(auto_download=True)
    return bundle, maia_scorer, maia_status


@st.cache_data(ttl=600, show_spinner=False)
def cached_fetch_lichess_pgn(username: str, max_games: int) -> str:
    """Cache recent Lichess game lookups for 10 minutes to stay polite to the API."""
    return fetch_lichess_games_pgn(username=username, max_games=max_games)


@st.cache_data(ttl=600, show_spinner=False)
def cached_fetch_chesscom(
    username: str,
    max_games: int,
    time_control: str | None = None,
) -> dict[str, Any]:
    """Cache recent Chess.com archive lookups for 10 minutes to stay polite to the API."""
    return fetch_chesscom_games(
        username=username,
        max_games=max_games,
        time_control=time_control,
    )


# ---------------------------------------------------------------------------
# Styling & Tab 1 Helpers (100% Jargon-Free for Chess Players)
# ---------------------------------------------------------------------------

_VERDICT_STYLE = {
    "Flagged": {"accent": "#dc2626", "bg": "#fef2f2", "border": "#fca5a5", "emoji": "🚩"},
    "Borderline (Needs More Games)": {
        "accent": "#d97706",
        "bg": "#fffbeb",
        "border": "#fcd34d",
        "emoji": "⚖️",
    },
    "Cleared": {"accent": "#059669", "bg": "#ecfdf5", "border": "#6ee7b7", "emoji": "✅"},
}

_SEVERITY_COLOR = {
    "high": ("#b91c1c", "#fee2e2"),
    "medium": ("#b45309", "#fef3c7"),
    "low": ("#047857", "#d1fae5"),
    "neutral": ("#4b5563", "#f3f4f6"),
}


def _render_verdict_card(report: dict[str, Any]) -> None:
    """Render the dynamic verdict summary card with optional OOD / limited-mode badges."""
    verdict = report["verdict"]
    st_cfg = _VERDICT_STYLE.get(verdict, _VERDICT_STYLE["Cleared"])
    elo_mapping = report.get("elo_mapping") or {}
    elo_val = report.get("mean_elo")
    raw_elo = elo_mapping.get("raw_mean_elo")

    if elo_mapping.get("is_out_of_distribution") and raw_elo is not None and pd.notna(raw_elo):
        elo_txt = f"~{round(float(raw_elo))} Chess.com → ~{round(float(elo_val))} est. Lichess"
    elif elo_val is not None and pd.notna(elo_val):
        elo_txt = f"~{round(float(elo_val))} Elo ({report['elo_band_label']})"
    else:
        elo_txt = report["elo_band_label"]

    n_g = int(report["n_games_used"])
    g_word = "game" if n_g == 1 else "games"
    score_pct = int(round(float(report["display_score"]) * 100))
    thr_pct = int(round(float(report["threshold_used"]) * 100))

    badge_pills: list[str] = []
    if elo_mapping.get("ood_badge"):
        badge_pills.append(
            '<span style="font-size:0.78rem;font-weight:700;color:#9a3412;'
            'background:#ffedd5;border:1px solid #fdba74;padding:3px 9px;border-radius:999px;">'
            f'{escape(str(elo_mapping["ood_badge"]))}</span>'
        )
    if elo_mapping.get("limited_eval_badge"):
        badge_pills.append(
            '<span style="font-size:0.78rem;font-weight:700;color:#3730a3;'
            'background:#e0e7ff;border:1px solid #a5b4fc;padding:3px 9px;border-radius:999px;">'
            f'{escape(str(elo_mapping["limited_eval_badge"]))}</span>'
        )
    badges_html = (
        f'<div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:8px;">{"".join(badge_pills)}</div>'
        if badge_pills
        else ""
    )

    html = f"""
    <div style="
        background:{st_cfg['bg']};
        border:1px solid {st_cfg['border']};
        border-left:6px solid {st_cfg['accent']};
        border-radius:10px;
        padding:18px 22px;
        margin:12px 0 18px 0;
        color:#111827;
        font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
    ">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
        <div style="font-size:1.35rem;font-weight:700;color:{st_cfg['accent']};">
          {st_cfg['emoji']} {escape(verdict)} — {escape(report['player'])}
        </div>
        <div style="font-size:0.9rem;color:#374151;background:#ffffff;padding:4px 10px;border-radius:999px;border:1px solid #e5e7eb;">
          {escape(elo_txt)} &nbsp;·&nbsp; {n_g} {g_word} &nbsp;·&nbsp; Engine-like score: <strong>{score_pct}%</strong> (review cutoff: {thr_pct}%)
        </div>
      </div>
      {badges_html}
      <p style="margin:10px 0 0 0;font-size:1.0rem;line-height:1.5;color:#1f2937;">
        {escape(report['explanation'])}
      </p>
    </div>
    """
    st.html(html)


def _render_signal_cards(signals: list[dict[str, Any]]) -> None:
    """Render the 3-signal visual breakdown side by side with intuitive gauges."""
    cols = st.columns(3, gap="medium")
    for col, sig in zip(cols, signals):
        fg, bg = _SEVERITY_COLOR.get(sig["severity"], _SEVERITY_COLOR["neutral"])
        with col:
            st.html(
                f"""
                <div style="
                    border:1px solid #e5e7eb;
                    border-radius:10px;
                    padding:14px 16px 6px 16px;
                    background:#ffffff;
                    color:#111827;
                    font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
                ">
                  <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:6px;">
                    <span style="font-weight:700;font-size:0.98rem;">{escape(sig['title'])}</span>
                    <span style="font-size:0.78rem;font-weight:600;color:{fg};background:{bg};padding:2px 8px;border-radius:999px;white-space:nowrap;">
                      {escape(sig['badge'])}
                    </span>
                  </div>
                  <div style="font-size:0.86rem;color:#111827;margin-bottom:2px;">
                    <strong>Player:</strong> {escape(sig['player_metric_label'])}
                  </div>
                  <div style="font-size:0.82rem;color:#6b7280;margin-bottom:6px;">
                    {escape(sig['peer_metric_label'])}
                  </div>
                </div>
                """
            )
            st.progress(max(0.0, min(1.0, float(sig["gauge_pct"]) / 100.0)))
            st.caption(sig["summary"])


def _render_per_game_timeline(per_game: list[dict[str, Any]]) -> None:
    """Show a clean per-game table and score chart for multi-game lookups."""
    if len(per_game) <= 1:
        return

    st.subheader("Game-by-Game Timeline")
    rows = []
    for idx, g in enumerate(per_game, start=1):
        crit_p = f"{g['crit_cpl_mean'] / 100.0:.2f} pawns" if pd.notna(g["crit_cpl_mean"]) else "n/a"
        u1 = f"{round(g['frac_moves_under_1s'] * 100)}%" if pd.notna(g["frac_moves_under_1s"]) else "n/a"
        mp = f"{round(g['maia_mean_prob'] * 100)}%" if pd.notna(g["maia_mean_prob"]) else "n/a"
        rows.append(
            {
                "Game": f"#{idx} ({g['game_id']})",
                "Color": g["color"].title(),
                "Opponent": g["opponent"],
                "Est. Elo": round(g["player_elo"]) if pd.notna(g["player_elo"]) else None,
                "Time Control": g["time_control"],
                "Engine-Like Score": round(float(g["bot_score"]), 3),
                "Moves <1s": u1,
                "Avg Pawn Loss (Key Turns)": crit_p,
                "Human Move Match %": mp,
            }
        )
    df_view = pd.DataFrame(rows)
    chart_df = df_view.set_index("Game")[["Engine-Like Score"]]
    st.bar_chart(chart_df, height=180)
    st.dataframe(df_view, hide_index=True, use_container_width=True)


def _render_top_moves(report: dict[str, Any]) -> None:
    """Render the top 3 standout turning-point moves with responsive SVG chess boards."""
    moves = report.get("top_moves", [])
    if not moves:
        return

    st.subheader(
        f"Top {len(moves)} Standout Turning-Point Moves "
        f"({report['top_game_id']}, {report['top_game_color'].title()})"
    )
    cols = st.columns(len(moves), gap="medium")
    for col, m in zip(cols, moves):
        with col:
            if m.get("board_svg"):
                st.html(
                    f'<div style="display:flex;justify-content:center;margin-bottom:8px;">'
                    f'<div style="max-width:360px;width:100%;">{m["board_svg"]}</div></div>'
                )
            st.markdown(f"**{m['move_label']}** · `{m['tag']}`")
            st.write(f"**Move quality:** {m['eval_drop_label']}  \n**Clock:** {m['think_time_label']}")
            st.caption(m["maia_caption"])


def _render_interactive_move_board(report: dict[str, Any]) -> None:
    """Interactive board at the bottom of Tab 1: click any critical or SAN move to jump there."""
    moves_by_id: dict[str, list[dict[str, Any]]] = report.get("game_moves_by_id") or {}
    if not moves_by_id:
        return

    st.divider()
    st.subheader("Interactive Move Explorer")
    st.caption(
        "Click any key turning point or move below (like e4 or d5) to update the board, "
        "highlight the last move, and read a plain-English note."
    )

    per_game = report.get("per_game") or []
    game_options = [g["game_id"] for g in per_game if g["game_id"] in moves_by_id]
    if not game_options:
        game_options = list(moves_by_id.keys())

    default_gid = report["top_game_id"] if report["top_game_id"] in game_options else game_options[0]
    meta_by_id = {g["game_id"]: g for g in per_game}

    top_bar_l, top_bar_r = st.columns([3, 1], vertical_alignment="bottom")
    with top_bar_l:
        if len(game_options) > 1:
            selected_gid = st.selectbox(
                "Game to explore",
                options=game_options,
                index=game_options.index(default_gid),
                format_func=lambda gid: (
                    f"{gid} ({meta_by_id[gid]['color'].title()} vs {meta_by_id[gid]['opponent']})"
                    if gid in meta_by_id
                    else gid
                ),
                key="interactive_game_select",
            )
        else:
            selected_gid = default_gid
    with top_bar_r:
        flip_board = st.checkbox("Flip board", value=False, key="interactive_flip_board")

    game_moves = moves_by_id.get(selected_gid, [])
    if not game_moves:
        return

    # Reset selected ply whenever the user switches to a different player or game.
    board_sig = f"{report['player']}|{selected_gid}"
    if st.session_state.get("interactive_board_sig") != board_sig:
        st.session_state["interactive_board_sig"] = board_sig
        st.session_state["interactive_selected_ply"] = None

    g_info = meta_by_id.get(selected_gid, {})
    base_orient_white = str(g_info.get("color", report.get("top_game_color", "white"))) == "white"
    orient_white = (not base_orient_white) if flip_board else base_orient_white

    board_state = select_board_move_state(
        game_moves=game_moves,
        selected_ply=st.session_state.get("interactive_selected_ply"),
        orientation_white=orient_white,
        board_size=400,
        default_to_critical=True,
        maia_available=bool(report.get("maia_available", False)),
        selected_player=report["player"],
    )
    active_ply = board_state["selected_ply"]
    st.session_state["interactive_selected_ply"] = active_ply

    col_board, col_moves = st.columns([1.08, 1.0], gap="large")

    with col_board:
        if board_state["board_svg"]:
            st.html(
                f'<div style="display:flex;justify-content:center;margin-bottom:8px;">'
                f'<div style="max-width:400px;width:100%;">{board_state["board_svg"]}</div></div>'
            )

        nav_prev, nav_lbl, nav_next = st.columns([1, 1.4, 1], vertical_alignment="center")
        with nav_prev:
            if st.button(
                "◀ Prev",
                disabled=board_state["prev_ply"] is None,
                key=f"nav_prev_{selected_gid}",
                use_container_width=True,
            ):
                st.session_state["interactive_selected_ply"] = board_state["prev_ply"]
                st.rerun()
        with nav_lbl:
            st.markdown(
                f"<div style='text-align:center;font-weight:700;'>"
                f"{escape(board_state['move_label'])}</div>",
                unsafe_allow_html=True,
            )
        with nav_next:
            if st.button(
                "Next ▶",
                disabled=board_state["next_ply"] is None,
                key=f"nav_next_{selected_gid}",
                use_container_width=True,
            ):
                st.session_state["interactive_selected_ply"] = board_state["next_ply"]
                st.rerun()

        # Plain-English move note card directly below the board.
        st.html(
            f"""
            <div style="
                background:#f9fafb;
                border:1px solid #e5e7eb;
                border-left:4px solid #2563eb;
                border-radius:8px;
                padding:12px 14px;
                margin-top:8px;
                color:#1f2937;
                font-size:0.93rem;
                line-height:1.45;
                font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
            ">
              <strong>Move Note — {escape(board_state['move_label'])}:</strong>
              {escape(board_state['move_note'])}
            </div>
            """
        )

    with col_moves:
        # Quick-jump buttons for standout / critical moves.
        key_moves = [m for m in game_moves if m.get("is_top_move")]
        if not key_moves:
            key_moves = [m for m in game_moves if m.get("is_sharp_critical")][:6]
        if key_moves:
            st.markdown("**Key Turning Points**")
            k_cols = st.columns(min(3, len(key_moves)))
            for idx_k, km in enumerate(key_moves):
                k_ply = int(km["ply"])
                lbl = f"★ {km['move_no']}{km['side_dot']} {km['move_san']}"
                with k_cols[idx_k % len(k_cols)]:
                    if st.button(
                        lbl,
                        key=f"crit_btn_{selected_gid}_{k_ply}",
                        type="primary" if active_ply == k_ply else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state["interactive_selected_ply"] = k_ply
                        st.rerun()

        st.markdown("**All Moves (Click any move to inspect)**")
        # Group plies into standard White / Black move-number pairs.
        move_pairs: dict[int, dict[str, dict[str, Any]]] = {}
        for mv in game_moves:
            m_no = int(mv["move_no"])
            slot = "w" if mv["is_white"] else "b"
            move_pairs.setdefault(m_no, {})[slot] = mv

        with st.container(height=340):
            for m_no in sorted(move_pairs.keys()):
                pair = move_pairs[m_no]
                c_num, c_w, c_b = st.columns([0.5, 1.2, 1.2], vertical_alignment="center")
                with c_num:
                    st.markdown(f"<span style='color:#6b7280;font-weight:600;'>{m_no}.</span>", unsafe_allow_html=True)
                with c_w:
                    w_mv = pair.get("w")
                    if w_mv:
                        w_ply = int(w_mv["ply"])
                        w_mark = " ★" if w_mv.get("is_top_move") else ""
                        if st.button(
                            f"{w_mv['move_san']}{w_mark}",
                            key=f"mv_btn_{selected_gid}_{w_ply}",
                            type="primary" if active_ply == w_ply else "secondary",
                            use_container_width=True,
                        ):
                            st.session_state["interactive_selected_ply"] = w_ply
                            st.rerun()
                with c_b:
                    b_mv = pair.get("b")
                    if b_mv:
                        b_ply = int(b_mv["ply"])
                        b_mark = " ★" if b_mv.get("is_top_move") else ""
                        if st.button(
                            f"{b_mv['move_san']}{b_mark}",
                            key=f"mv_btn_{selected_gid}_{b_ply}",
                            type="primary" if active_ply == b_ply else "secondary",
                            use_container_width=True,
                        ):
                            st.session_state["interactive_selected_ply"] = b_ply
                            st.rerun()


# ---------------------------------------------------------------------------
# Tab 2: Technical Stats, Elo Mapping, Sensitivity & Benchmarks
# ---------------------------------------------------------------------------


def _render_active_technical_stats(report: dict[str, Any] | None) -> None:
    """Display technical diagnostics (z-scores, entropy, log-odds, Elo mapping) in Tab 2."""
    st.subheader("Technical Diagnostics (Latest Analysis)")
    if report is None:
        st.caption("Run an analysis on Tab 1 to inspect z-scores, timing entropy, log-odds, and rating mapping.")
        return

    t = report["technical_stats"]
    em = t.get("elo_mapping") or {}

    def _f(val: Any, fmt: str = ".3f") -> str:
        return f"{float(val):{fmt}}" if val is not None and pd.notna(val) else "n/a"

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Rollup & Calibration**")
        st.table(
            pd.DataFrame(
                [
                    ("Display score", _f(t["display_score"], ".4f")),
                    ("Decision threshold", _f(t["threshold_used"], ".4f")),
                    ("Damped log-odds", _f(t["account_log_odds"], "+.2f")),
                    ("Damping alpha", _f(t["damping_alpha"], ".2f")),
                    ("Train BOT prior", _f(t["prior_bot_rate"], ".4f")),
                ],
                columns=["Metric", "Value"],
            )
        )
    with c2:
        st.markdown("**Timing & IPR z-scores**")
        st.table(
            pd.DataFrame(
                [
                    ("Think-time entropy (bits)", _f(t["think_time_entropy"], ".2f")),
                    ("Lag-1 autocorr", _f(t["think_time_lag1_autocorr"], ".3f")),
                    ("Complexity-time corr (rho)", _f(t["complexity_time_corr"], ".3f")),
                    ("Sharp/crit <2s z", _f(t["frac_sharp_crit_under_2s_z"], "+.2f")),
                    ("Trivial/crit ratio z", _f(t["trivial_vs_crit_time_ratio_z"], "+.2f")),
                    ("Overall CPL mean z", _f(t["cpl_mean_z"], "+.2f")),
                    ("Critical CPL mean z", _f(t["crit_cpl_mean_z"], "+.2f")),
                    ("Critical <=10cp rate z", _f(t["crit_frac_cpl_le_10_z"], "+.2f")),
                ],
                columns=["Metric", "Value"],
            )
        )
    with c3:
        st.markdown("**Maia & Elo Mapping**")
        st.table(
            pd.DataFrame(
                [
                    ("Mean Maia prob", _f(t["maia_mean_prob"], ".3f")),
                    ("Inhuman rate (P<0.10 & CPL<=10)", _f(t["maia_inhuman_rate"], ".3f")),
                    ("Inhuman moves", f"{int(round(t['maia_inhuman_count']))}/{int(t['n_maia_scored'])}"),
                    ("Source", str(em.get("source", "n/a"))),
                    ("Raw → Mapped Elo", f"{_f(em.get('raw_mean_elo'), '.0f')} → {_f(em.get('mapped_mean_elo'), '.0f')}"),
                    ("Offset applied", _f(em.get("mean_offset_applied"), "+.0f")),
                    ("Confidence tier", str(em.get("confidence_tier", "n/a"))),
                    ("Eval coverage", str(em.get("has_eval_coverage", "n/a"))),
                ],
                columns=["Metric", "Value"],
            )
        )


def _render_benchmarks_tab(active_report: dict[str, Any] | None) -> None:
    """Tab 2: methodology, technical stats, Elo mapping & sensitivity, and benchmarks."""
    st.header("How It Works & Benchmarks")

    st.markdown(
        """
        This app wraps the frozen **v2.5 Chess BOT Detector** (`models/v25_ipr_detector.joblib`)
        using three complementary signals — never a black-box rating cutoff or game-format shortcut:

        1. **Clock & Pacing Habits** — Post-opening (`ply > 10`) think-time entropy, lag-1
           autocorrelation, complexity-time correlation, and Elo-normalized inverse-complexity timing.
        2. **Accuracy vs. Rating Peers (IPR)** — Overall and critical-position centipawn loss
           converted to train-only human Elo-band z-scores.
        3. **Human-Like vs. Engine-Like Choices (Maia)** — Top-5 highest-leverage critical moves
           scored with band-matched **Maia** ONNX models (`maia-1300/1700/1900`).
        """
    )

    _render_active_technical_stats(active_report)

    st.subheader("Chess.com Elo Mapping & Sensitivity Validation")
    st.markdown(
        """
        Because v2.5 was trained strictly on **Lichess** games (Glicko-2, 1500 start), Chess.com
        ratings (Glicko-1, lower pool baseline) are **out-of-distribution**. Rather than applying a
        single flat offset everywhere, `src/elo_mapping.py` uses a **piecewise, time-control-aware**
        curve (`bullet`, `blitz`, `rapid`, `classical`) whose offset narrows toward parity above
        2200 Elo. Every Chess.com lookup carries an explicit **Experimental / Out-of-Distribution**
        badge, and games without `%eval` stay unmarked in **Experimental / Limited (Clock-Only)**
        mode unless optional local Stockfish enrichment is enabled.

        An optional hook (`fit_user_elo_mapping` and `fit_user_domain_calibrator`) lets advanced
        users supply their own paired ratings or verified labeled games with group-aware splits —
        zero synthetic/fabricated BOT labels are ever created.
        """
    )

    if HELD_OUT_SENSITIVITY_SUMMARY:
        meta = HELD_OUT_SENSITIVITY_META
        sens_df = pd.DataFrame(HELD_OUT_SENSITIVITY_SUMMARY)
        sens_view = pd.DataFrame(
            {
                "Scenario": sens_df["offset_label"],
                "Band Changes": (sens_df["band_change_rate"] * 100).round(1).astype(str) + "%",
                "Maia Band Changes": (sens_df["maia_model_change_rate"] * 100).round(1).astype(str) + "%",
                "CPL z Mean |Δ|": sens_df["cpl_z_mean_abs_shift"].round(3),
                "Inv-Complexity z |Δ|": sens_df["inv_complexity_z_mean_abs_shift"].round(3),
                "Human FPR": (sens_df["human_fpr"] * 100).round(2).astype(str) + "%",
                "2500+ Human FPR": (sens_df["human_fpr_2500_plus"] * 100).round(2).astype(str) + "%",
                "BOT Recall": (sens_df["bot_recall"] * 100).round(2).astype(str) + "%",
            }
        )
        st.dataframe(sens_view, hide_index=True, use_container_width=True)
        st.caption(
            f"Measured on held-out {meta['split']} split ({meta['dataset']}, "
            f"{meta['n_games']} games / {meta['n_player_games']} player-games) without modifying "
            "the frozen v2.5 bundle. A flat +300 Elo shift flips 52.8% of player-game bands and "
            "reduces BOT recall by 3.8 percentage points; piecewise mapping cuts band drift sharply "
            "while keeping human FPR ≤0.53%."
        )

    st.subheader("Why Multi-Game Rollups (α = 0.70) Matter")
    st.markdown(
        """
        Any strong human can play one unusually crisp or fast game by chance. For multi-game
        lookups (`N = 1–10`), calibrated single-game probabilities are combined via a
        **damped Bayesian log-odds rollup** (`α = 0.70`, tuned strictly on validation accounts).
        """
    )

    st.info(
        "**Honest Scope & Limitations:** v2.5 was trained and evaluated strictly on **Lichess BOT vs. human** "
        "accounts with both `%eval` and `%clk` annotations — **not** selective human cheating (e.g., a human "
        "checking an engine on 1–2 moves in a single game). Treat any flag as a transparent screening prompt "
        "for human review, never automated proof."
    )

    st.subheader("Final v2.5 Unseen-Account Benchmarks (Held-Out Test Set)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Single-Game Recall", "83.8%", "vs. 87.5% precision")
    m2.metric("N = 10 Rollup Recall", "97.0%", "α = 0.70 damped")
    m3.metric("Test PR-AUC (Single)", "0.925", "12.2× vs. Dummy (0.076)")
    m4.metric("Probe B ROC-AUC", "0.489", "Random = 0.50 (no source leak)")

    st.markdown("#### Multi-Game Unseen-Account Rollup (Fixed-N Panels, R = 200 Draws, α = 0.70)")
    rollup_df = pd.DataFrame(
        [
            {"Games (N)": 1, "BOT Recall @ ≤1% 2500+ FPR": "71.7%", "PR-AUC": "0.735", "Dummy Base PR-AUC": "0.017"},
            {"Games (N)": 3, "BOT Recall @ ≤1% 2500+ FPR": "89.3%", "PR-AUC": "0.898", "Dummy Base PR-AUC": "0.017"},
            {"Games (N)": 5, "BOT Recall @ ≤1% 2500+ FPR": "93.3%", "PR-AUC": "0.935", "Dummy Base PR-AUC": "0.017"},
            {"Games (N)": 10, "BOT Recall @ ≤1% 2500+ FPR": "97.0%", "PR-AUC": "0.964", "Dummy Base PR-AUC": "0.017"},
        ]
    )
    st.dataframe(rollup_df, hide_index=True, use_container_width=True)

    st.markdown("#### Single-Game Error Slices by Elo Band (Held-Out Test, t* = 0.5934)")
    elo_df = pd.DataFrame(
        [
            {"Elo Band": "<1500", "Player-Games": 403, "Human FPR": "0.27%", "BOT Precision": "96.4%", "BOT Recall": "90.0%"},
            {"Elo Band": "1500–2000", "Player-Games": 1063, "Human FPR": "0.93%", "BOT Precision": "90.0%", "BOT Recall": "84.4%"},
            {"Elo Band": "2000–2500", "Player-Games": 335, "Human FPR": "1.86%", "BOT Precision": "57.1%", "BOT Recall": "66.7%"},
            {"Elo Band": "2500+", "Player-Games": 65, "Human FPR": "1.64%", "BOT Precision": "75.0%", "BOT Recall": "75.0%"},
        ]
    )
    st.dataframe(elo_df, hide_index=True, use_container_width=True)
    st.caption(
        "Source-confound audit (Probe B, humans only, Lichess API vs. local PGN): ROC-AUC = 0.4892 "
        "(no source shortcut). Zero game-format metadata (base time, increment, time-control bucket) "
        "is fed into the model."
    )


# ---------------------------------------------------------------------------
# Main App Layout
# ---------------------------------------------------------------------------


def main() -> None:
    st.title("♟️ Chess BOT Detector (v2.5)")
    st.caption(
        "Plain-English screening for engine-like vs. human play using clock habits, "
        "rating-adjusted accuracy, and Maia human-move comparison."
    )

    bundle, maia_scorer, maia_status = load_runtime_resources()

    # Keep the latest raw PGN & source flags in session state so switching sides/moves is instant.
    st.session_state.setdefault("active_pgn", None)
    st.session_state.setdefault("active_target_user", None)
    st.session_state.setdefault("active_source_label", None)
    st.session_state.setdefault("active_source", "auto")
    st.session_state.setdefault("active_allow_missing_eval", False)
    st.session_state.setdefault("active_stockfish_status", None)
    st.session_state.setdefault("active_max_games", 10)
    st.session_state.setdefault("active_error", None)

    active_report: dict[str, Any] | None = None
    tab_analyze, tab_how = st.tabs(["Analyze Player or PGN", "How It Works & Benchmarks"])

    with tab_analyze:
        # One-click sample demo bar so visitors can try the app without any API call.
        st.markdown("**Try a built-in example (no account lookup needed):**")
        d_cols = st.columns(3)
        for col, (demo_key, demo) in zip(d_cols, SAMPLE_DEMOS.items()):
            with col:
                if st.button(demo["label"], key=f"demo_{demo_key}", use_container_width=True):
                    st.session_state["active_pgn"] = demo["pgn"]
                    st.session_state["active_target_user"] = demo["target_username"]
                    st.session_state["active_source_label"] = f"Sample example — {demo['short_description']}"
                    st.session_state["active_source"] = "lichess"
                    st.session_state["active_allow_missing_eval"] = False
                    st.session_state["active_stockfish_status"] = None
                    st.session_state["active_max_games"] = 10
                    st.session_state["active_error"] = None
                    st.session_state["interactive_selected_ply"] = None

        st.divider()

        input_mode = st.radio(
            "Input mode",
            options=["Lichess Username", "Chess.com Username", "Paste or Upload PGN"],
            horizontal=True,
        )

        if input_mode == "Lichess Username":
            c_user, c_n, c_btn = st.columns([3, 2, 1.3], vertical_alignment="bottom")
            with c_user:
                username_in = st.text_input(
                    "Lichess username",
                    placeholder="e.g., DrNykterstein or a Lichess BOT handle",
                )
            with c_n:
                max_games_in = st.slider(
                    "Recent analyzed games to fetch",
                    min_value=1,
                    max_value=10,
                    value=5,
                )
            with c_btn:
                run_lichess = st.button("Analyze Account", type="primary", use_container_width=True)

            if run_lichess:
                st.session_state["active_error"] = None
                with st.spinner(f"Fetching up to {max_games_in} analyzed game(s) from Lichess..."):
                    try:
                        pgn_fetched = cached_fetch_lichess_pgn(username_in, max_games_in)
                        st.session_state["active_pgn"] = pgn_fetched
                        st.session_state["active_target_user"] = username_in.strip()
                        st.session_state["active_source_label"] = (
                            f"Lichess lookup: {username_in.strip()} (up to {max_games_in} games)"
                        )
                        st.session_state["active_source"] = "lichess"
                        st.session_state["active_allow_missing_eval"] = False
                        st.session_state["active_stockfish_status"] = None
                        st.session_state["active_max_games"] = max_games_in
                        st.session_state["interactive_selected_ply"] = None
                    except LichessAPIError as exc:
                        st.session_state["active_pgn"] = None
                        st.session_state["active_error"] = exc.user_message

        elif input_mode == "Chess.com Username":
            c_user, c_tc, c_n, c_btn = st.columns([2.5, 1.5, 1.7, 1.3], vertical_alignment="bottom")
            with c_user:
                cc_user_in = st.text_input(
                    "Chess.com username",
                    placeholder="e.g., Hikaru or MagnusCarlsen",
                )
            with c_tc:
                cc_tc_label = st.selectbox(
                    "Time control",
                    options=["All live", "Bullet", "Blitz", "Rapid", "Classical"],
                    index=0,
                )
            with c_n:
                cc_max_games = st.slider(
                    "Recent games",
                    min_value=1,
                    max_value=10,
                    value=5,
                    key="cc_max_games_slider",
                )
            with c_btn:
                run_chesscom = st.button("Analyze Chess.com", type="primary", use_container_width=True)

            use_stockfish = st.checkbox(
                "Run local Stockfish analysis for move accuracy (if installed)",
                value=False,
                key="cc_stockfish_checkbox",
                help=(
                    "Chess.com games usually include clock times without move-by-move computer analysis. "
                    "Leave unchecked for a fast clock-only experimental screen."
                ),
            )
            st.caption(
                "Experimental: this checker was trained on Lichess games, so Chess.com ratings "
                "are converted to an estimated Lichess equivalent."
            )

            if run_chesscom:
                st.session_state["active_error"] = None
                tc_filter = None if cc_tc_label == "All live" else cc_tc_label.lower()
                with st.spinner(f"Fetching up to {cc_max_games} recent game(s) from Chess.com..."):
                    try:
                        cc_payload = cached_fetch_chesscom(cc_user_in, cc_max_games, tc_filter)
                        pgn_cc = cc_payload["pgn_text"]
                        sf_status = None
                        if use_stockfish:
                            with st.spinner("Running optional local Stockfish analysis..."):
                                pgn_cc, sf_status = enrich_pgn_with_stockfish(pgn_cc, enabled=True)
                        st.session_state["active_pgn"] = pgn_cc
                        st.session_state["active_target_user"] = cc_payload["username"]
                        st.session_state["active_source_label"] = (
                            f"Chess.com lookup: {cc_payload['username']} "
                            f"({cc_payload['n_games']} game(s), {cc_tc_label.lower()})"
                        )
                        st.session_state["active_source"] = "chesscom"
                        st.session_state["active_allow_missing_eval"] = True
                        st.session_state["active_stockfish_status"] = sf_status
                        st.session_state["active_max_games"] = cc_max_games
                        st.session_state["interactive_selected_ply"] = None
                    except ChessComAPIError as exc:
                        st.session_state["active_pgn"] = None
                        st.session_state["active_error"] = exc.user_message

        else:
            uploaded = st.file_uploader("Upload a .pgn file (single or multi-game)", type=["pgn", "txt"])
            pasted = st.text_area(
                "Or paste PGN text (computer analysis and clock times give the fullest check)",
                height=160,
                placeholder='[Event "..."]\n[White "Alice"]\n...\n1. e4 { [%eval 0.25] [%clk 0:03:00] } ...',
            )
            run_pgn = st.button("Analyze PGN", type="primary")
            if run_pgn:
                pgn_data = ""
                if uploaded is not None:
                    pgn_data = uploaded.getvalue().decode("utf-8", errors="replace")
                elif pasted.strip():
                    pgn_data = pasted
                st.session_state["active_pgn"] = pgn_data
                st.session_state["active_target_user"] = None
                st.session_state["active_source_label"] = (
                    f"Uploaded file: {uploaded.name}" if uploaded is not None else "Pasted PGN"
                )
                st.session_state["active_source"] = "auto"
                st.session_state["active_allow_missing_eval"] = False
                st.session_state["active_stockfish_status"] = None
                st.session_state["active_max_games"] = 10
                st.session_state["interactive_selected_ply"] = None
                st.session_state["active_error"] = (
                    None if pgn_data.strip() else "Please upload a .pgn file or paste PGN text first."
                )

        if not maia_status.get("available", False):
            st.info(maia_status["message"])

        if st.session_state["active_error"]:
            st.error(st.session_state["active_error"])

        sf_notice = st.session_state.get("active_stockfish_status")
        if sf_notice and sf_notice.get("requested"):
            if sf_notice.get("applied"):
                st.success(sf_notice["message"])
            else:
                st.info(sf_notice["message"])

        active_pgn = st.session_state["active_pgn"]
        if active_pgn:
            with st.spinner("Checking games and building plain-English breakdown..."):
                result = analyze_pgn_text(
                    pgn_text=active_pgn,
                    bundle=bundle,
                    maia_scorer=maia_scorer,
                    target_username=st.session_state["active_target_user"],
                    max_games=int(st.session_state["active_max_games"]),
                    allow_missing_eval=bool(st.session_state["active_allow_missing_eval"]),
                    source=str(st.session_state["active_source"]),
                    stockfish_status=st.session_state.get("active_stockfish_status"),
                )

            if not result["ok"]:
                st.error(result["error_message"])
                for w in result.get("warnings", []):
                    st.warning(w)
            else:
                if st.session_state.get("active_source_label"):
                    st.caption(st.session_state["active_source_label"])

                # Let users switch between White/Black or players when analyzing a pasted PGN.
                players = result["available_players"]
                if len(players) > 1:
                    default_idx = (
                        players.index(result["selected_player"])
                        if result["selected_player"] in players
                        else 0
                    )
                    chosen = st.selectbox(
                        "Inspect player",
                        options=players,
                        index=default_idx,
                        key="inspect_player_select",
                    )
                    if chosen != result["selected_player"]:
                        result = analyze_pgn_text(
                            pgn_text=active_pgn,
                            bundle=bundle,
                            maia_scorer=maia_scorer,
                            target_username=chosen,
                            max_games=int(st.session_state["active_max_games"]),
                            allow_missing_eval=bool(st.session_state["active_allow_missing_eval"]),
                            source=str(st.session_state["active_source"]),
                            stockfish_status=st.session_state.get("active_stockfish_status"),
                        )

                for w in result.get("warnings", []):
                    st.warning(w)

                active_report = build_plain_english_report(result, bundle)
                _render_verdict_card(active_report)
                _render_signal_cards(active_report["signals"])
                _render_per_game_timeline(active_report["per_game"])
                _render_top_moves(active_report)
                _render_interactive_move_board(active_report)

    with tab_how:
        _render_benchmarks_tab(active_report)


if __name__ == "__main__":
    main()
