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

from src.v25_explainer import build_plain_english_report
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
# Cached Resources & Polite API Fetcher
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading frozen v2.5 detector & Maia human-move model...")
def load_runtime_resources() -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """Load the frozen v2.5 joblib bundle and initialize live Maia ONNX scoring once."""
    bundle = load_v25_bundle()
    maia_scorer, maia_status = build_live_maia_scorer(auto_download=True)
    return bundle, maia_scorer, maia_status


@st.cache_data(ttl=600, show_spinner=False)
def cached_fetch_lichess_pgn(username: str, max_games: int) -> str:
    """Cache recent Lichess game lookups for 10 minutes to stay polite to the API."""
    return fetch_lichess_games_pgn(username=username, max_games=max_games)


# ---------------------------------------------------------------------------
# Styling Helpers (Light-mode-clean, minimal visual hierarchy)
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
    """Render the dynamic verdict summary card with tailored plain-English explanation."""
    verdict = report["verdict"]
    st_cfg = _VERDICT_STYLE.get(verdict, _VERDICT_STYLE["Cleared"])
    elo_val = report.get("mean_elo")
    elo_txt = (
        f"~{round(float(elo_val))} Elo ({report['elo_band_label']})"
        if elo_val is not None and pd.notna(elo_val)
        else report["elo_band_label"]
    )
    n_g = int(report["n_games_used"])
    g_word = "game" if n_g == 1 else "games"
    score_pct = int(round(float(report["display_score"]) * 100))
    thr_pct = int(round(float(report["threshold_used"]) * 100))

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
          {escape(elo_txt)} &nbsp;·&nbsp; {n_g} {g_word} &nbsp;·&nbsp; Risk score: <strong>{score_pct}%</strong> (flag at {thr_pct}%)
        </div>
      </div>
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
                "Elo": round(g["player_elo"]) if pd.notna(g["player_elo"]) else None,
                "Time Control": g["time_control"],
                "Risk Score": round(float(g["bot_score"]), 3),
                "Moves <1s": u1,
                "Avg Loss (Critical)": crit_p,
                "Maia Human %": mp,
            }
        )
    df_view = pd.DataFrame(rows)
    chart_df = df_view.set_index("Game")[["Risk Score"]]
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
                # Center the 360px SVG while keeping it responsive on narrow screens.
                st.html(
                    f'<div style="display:flex;justify-content:center;margin-bottom:8px;">'
                    f'<div style="max-width:360px;width:100%;">{m["board_svg"]}</div></div>'
                )
            st.markdown(f"**{m['move_label']}** · `{m['tag']}`")
            st.write(f"**Eval drop:** {m['eval_drop_label']}  \n**Clock:** {m['think_time_label']}")
            st.caption(m["maia_caption"])


def _render_technical_expander(report: dict[str, Any]) -> None:
    """Optional power-user view exposing z-scores, entropy, and Bayesian log-odds."""
    t = report["technical_stats"]

    def _f(val: Any, fmt: str = ".3f") -> str:
        return f"{float(val):{fmt}}" if val is not None and pd.notna(val) else "n/a"

    with st.expander("Show technical stats (z-scores / entropy / log-odds)"):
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
            st.markdown("**Maia Divergence**")
            st.table(
                pd.DataFrame(
                    [
                        ("Mean Maia prob", _f(t["maia_mean_prob"], ".3f")),
                        ("Inhuman rate (P<0.10 & CPL<=10)", _f(t["maia_inhuman_rate"], ".3f")),
                        ("Inhuman moves", f"{int(round(t['maia_inhuman_count']))}/{int(t['n_maia_scored'])}"),
                        ("Backend status", str(t["maia_status_reason"] or "n/a")),
                    ],
                    columns=["Metric", "Value"],
                )
            )


def _render_benchmarks_tab() -> None:
    """Tab 2: plain-English methodology, α=0.70 rollup rationale, scope, and v2.5 metrics."""
    st.header("How It Works & Unseen-Account Benchmarks")

    st.markdown(
        """
        This app wraps our frozen **v2.5 Chess BOT Detector** (`models/v25_ipr_detector.joblib`)
        to screen chess player-games using three complementary, chess-meaningful signals —
        never a black-box rating cutoff or game-format shortcut:

        1. **Clock & Pacing Habits** — Measures how varied a player's think times are and whether
           they actually slow down on sharp, balanced turning points (normalized inside their own
           rating band so fast 2500+ bullet players are compared against 2500+ peers).
        2. **Accuracy vs. Rating Peers** — Compares average pawn loss and near-best move rates
           on critical balanced positions against typical human players at that Elo band.
        3. **Human-Like vs. Engine-Like Choices (Maia)** — Scores the top 5 highest-leverage
           critical moves using band-matched **Maia** neural networks trained on real human games,
           spotting precise engine finds that human peers rarely consider.
        """
    )

    st.subheader("Why Multi-Game Rollups (α = 0.70) Matter")
    st.markdown(
        """
        Any strong human can play one unusually crisp or fast game by chance. Rather than overreacting
        to a single game, v2.5 combines calibrated single-game probabilities across **N = 1–10 games**
        using a **damped Bayesian log-odds rollup** (`α = 0.70`, tuned strictly on validation accounts).
        Damping softens correlated style quirks (like a fast bullet player naturally moving quickly every game)
        while letting genuine, repeated BOT patterns stack up rapidly.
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
        "Plain-English screening for Lichess BOT vs. human play using clock habits, "
        "rating-adjusted accuracy, and Maia human-move comparison."
    )

    bundle, maia_scorer, maia_status = load_runtime_resources()

    # Keep the latest raw PGN input in session state so switching sides or demos is instant.
    st.session_state.setdefault("active_pgn", None)
    st.session_state.setdefault("active_target_user", None)
    st.session_state.setdefault("active_source_label", None)
    st.session_state.setdefault("active_max_games", 10)
    st.session_state.setdefault("active_error", None)

    tab_analyze, tab_how = st.tabs(["Analyze Player or PGN", "How It Works & Benchmarks"])

    with tab_analyze:
        # One-click sample demo bar so visitors can try the app without hitting Lichess.
        st.markdown("**Try a built-in example (no Lichess lookup needed):**")
        d_cols = st.columns(3)
        for col, (demo_key, demo) in zip(d_cols, SAMPLE_DEMOS.items()):
            with col:
                if st.button(demo["label"], key=f"demo_{demo_key}", use_container_width=True):
                    st.session_state["active_pgn"] = demo["pgn"]
                    st.session_state["active_target_user"] = demo["target_username"]
                    st.session_state["active_source_label"] = f"Sample demo — {demo['short_description']}"
                    st.session_state["active_max_games"] = 10
                    st.session_state["active_error"] = None

        st.divider()

        input_mode = st.radio(
            "Input mode",
            options=["Lichess Username", "Paste or Upload PGN"],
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
                            f"Lichess API lookup: {username_in.strip()} (up to {max_games_in} games)"
                        )
                        st.session_state["active_max_games"] = max_games_in
                    except LichessAPIError as exc:
                        st.session_state["active_pgn"] = None
                        st.session_state["active_error"] = exc.user_message
        else:
            uploaded = st.file_uploader("Upload a .pgn file (single or multi-game)", type=["pgn", "txt"])
            pasted = st.text_area(
                "Or paste PGN text (requires %eval and %clk comments)",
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
                st.session_state["active_max_games"] = 10
                st.session_state["active_error"] = None if pgn_data.strip() else "Please upload a .pgn file or paste PGN text first."

        if not maia_status.get("available", False):
            st.info(maia_status["message"])

        if st.session_state["active_error"]:
            st.error(st.session_state["active_error"])

        active_pgn = st.session_state["active_pgn"]
        if active_pgn:
            with st.spinner("Scoring games and building plain-English breakdown..."):
                result = analyze_pgn_text(
                    pgn_text=active_pgn,
                    bundle=bundle,
                    maia_scorer=maia_scorer,
                    target_username=st.session_state["active_target_user"],
                    max_games=int(st.session_state["active_max_games"]),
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
                    default_idx = players.index(result["selected_player"]) if result["selected_player"] in players else 0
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
                        )

                for w in result.get("warnings", []):
                    st.warning(w)

                report = build_plain_english_report(result, bundle)
                _render_verdict_card(report)
                _render_signal_cards(report["signals"])
                _render_per_game_timeline(report["per_game"])
                _render_top_moves(report)
                _render_technical_expander(report)

    with tab_how:
        _render_benchmarks_tab()


if __name__ == "__main__":
    main()
