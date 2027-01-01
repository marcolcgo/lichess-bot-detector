"""Chess BOT Detector (v2.5) — Antique chess-club themed Streamlit web app.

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
    svg_to_data_uri,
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
# Antique Glossy Chess-Club Theme & Board Rendering Helpers
# ---------------------------------------------------------------------------

_CLUB_CSS = """
<style>
  :root {
    --club-bg: #141210;
    --club-surface: #1e1a17;
    --club-surface-top: rgba(46, 38, 30, 0.96);
    --club-surface-bot: rgba(23, 19, 16, 0.98);
    --club-ivory: #ece4d4;
    --club-muted: #bfb29a;
    --club-dim: #9a8d76;
    --club-gold: #c8a258;
    --club-gold-soft: rgba(200, 162, 88, 0.28);
    --club-emerald: #3d9b72;
    --club-amber: #d49a3a;
    --club-crimson: #c94a4a;
  }

  .stApp {
    background:
      radial-gradient(ellipse at 18% 0%, rgba(126, 92, 48, 0.16) 0%, transparent 48%),
      radial-gradient(ellipse at 85% 6%, rgba(84, 58, 32, 0.12) 0%, transparent 42%),
      var(--club-bg);
    color: var(--club-ivory);
  }

  /* Classic tournament serif headings paired with clean sans body text */
  .stApp h1, .stApp h2, .stApp h3, .club-serif {
    font-family: Georgia, "Iowan Old Style", "Palatino Linotype", "Book Antiqua", serif !important;
    color: var(--club-ivory);
    letter-spacing: 0.01em;
  }

  .stApp h1 {
    font-size: 2.25rem;
    font-weight: 700;
    color: #f3ead8;
    text-shadow: 0 2px 12px rgba(0, 0, 0, 0.55);
  }

  .stApp h2, .stApp h3 {
    color: #eadfc8;
  }

  /* Glossy dark walnut/obsidian card surface with subtle antique brass trim */
  .club-card {
    background: linear-gradient(180deg, var(--club-surface-top) 0%, var(--club-surface-bot) 100%);
    border: 1px solid var(--club-gold-soft);
    border-radius: 12px;
    box-shadow:
      inset 0 1px 0 rgba(255, 236, 194, 0.14),
      0 10px 26px rgba(0, 0, 0, 0.45);
    color: var(--club-ivory);
  }

  .club-verdict-card {
    padding: 20px 24px;
    margin: 14px 0 18px 0;
  }

  .club-signal-card {
    padding: 16px 18px 16px 18px;
    min-height: 224px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    margin-bottom: 10px;
  }

  .club-phase-card {
    padding: 14px 16px;
    text-align: left;
    margin-bottom: 8px;
  }

  .club-standout-card {
    padding: 12px 14px;
    margin-bottom: 8px;
  }

  .club-move-note {
    padding: 13px 16px;
    margin-top: 10px;
    border-left: 4px solid var(--club-gold);
    font-size: 0.93rem;
    line-height: 1.5;
    color: var(--club-ivory);
  }

  .club-pill {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 3px 10px;
    border-radius: 999px;
    border: 1px solid transparent;
    white-space: nowrap;
  }

  .club-meta-pill {
    display: inline-block;
    font-size: 0.86rem;
    color: #e6dac4;
    background: rgba(20, 17, 14, 0.78);
    border: 1px solid rgba(200, 162, 88, 0.30);
    padding: 5px 12px;
    border-radius: 999px;
  }

  .club-gauge-track {
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background: rgba(255, 248, 232, 0.09);
    overflow: hidden;
    border: 1px solid rgba(200, 162, 88, 0.16);
    margin: 6px 0 4px 0;
  }

  .club-gauge-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.25s ease;
  }

  /* Dark beveled wooden frame around every base64 SVG chess board */
  .chess-board-wrap {
    display: flex;
    justify-content: center;
    margin: 4px 0 10px 0;
  }

  .chess-board-frame {
    background: linear-gradient(145deg, #2d2219 0%, #17120e 100%);
    border: 2px solid rgba(200, 162, 88, 0.42);
    border-radius: 10px;
    padding: 8px;
    box-shadow:
      inset 0 1px 0 rgba(255, 232, 186, 0.20),
      0 14px 32px rgba(0, 0, 0, 0.62);
    width: 100%;
    box-sizing: border-box;
  }

  .chess-board-img {
    width: 100%;
    height: auto;
    display: block;
    border-radius: 4px;
  }

  .club-sidebar-note {
    background: linear-gradient(180deg, rgba(38, 31, 25, 0.92) 0%, rgba(22, 18, 15, 0.96) 100%);
    border: 1px solid rgba(200, 162, 88, 0.26);
    border-left: 3px solid var(--club-gold);
    border-radius: 10px;
    padding: 12px 14px;
    font-size: 0.84rem;
    line-height: 1.48;
    color: var(--club-muted);
  }

  .club-tip-line {
    font-size: 0.83rem;
    color: var(--club-dim);
    text-align: center;
    padding: 10px 14px;
    margin-top: 18px;
    border-top: 1px solid rgba(200, 162, 88, 0.16);
  }

  /* Sidebar polish */
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #191512 0%, #120f0d 100%);
    border-right: 1px solid rgba(200, 162, 88, 0.22);
  }

  /* Subtle antique-brass tabs */
  button[data-baseweb="tab"] {
    font-family: Georgia, "Iowan Old Style", "Palatino Linotype", serif !important;
    font-size: 0.98rem !important;
    color: var(--club-muted) !important;
  }
  button[data-baseweb="tab"][aria-selected="true"] {
    color: #f3e4be !important;
  }

  /* Clean button polish (subtle bevel & gold hover) */
  div[data-testid="stButton"] > button {
    border-radius: 8px;
    border: 1px solid rgba(200, 162, 88, 0.26);
    transition: border-color 0.15s ease, transform 0.12s ease;
  }
  div[data-testid="stButton"] > button:hover {
    border-color: rgba(200, 162, 88, 0.65);
  }

  /* Compact highlight styling for built-in example buttons via stable .st-key-* hooks */
  [class*="st-key-demo_"] button {
    background: linear-gradient(180deg, rgba(46, 38, 30, 0.95) 0%, rgba(27, 22, 18, 0.98) 100%);
    border: 1px solid rgba(200, 162, 88, 0.34);
    color: #f0e6d2;
    font-weight: 600;
  }

  /* Keep move buttons crisp & scannable */
  [class*="st-key-mv_btn_"] button {
    padding: 0.28rem 0.5rem;
    min-height: 2.0rem;
    font-size: 0.88rem;
  }
</style>
"""

_VERDICT_STYLE = {
    "Flagged": {
        "accent": "#d05a5a",
        "pill_bg": "rgba(180, 56, 56, 0.22)",
        "pill_border": "rgba(214, 96, 96, 0.45)",
        "emoji": "🚩",
    },
    "Borderline (Needs More Games)": {
        "accent": "#d9a043",
        "pill_bg": "rgba(212, 154, 58, 0.20)",
        "pill_border": "rgba(224, 174, 84, 0.45)",
        "emoji": "⚖️",
    },
    "Cleared": {
        "accent": "#46a97c",
        "pill_bg": "rgba(61, 155, 114, 0.20)",
        "pill_border": "rgba(86, 184, 140, 0.42)",
        "emoji": "✅",
    },
}

_SEVERITY_STYLE = {
    "high": {
        "fg": "#f0a0a0",
        "bg": "rgba(185, 58, 58, 0.22)",
        "border": "rgba(214, 96, 96, 0.42)",
        "bar": "linear-gradient(90deg, #a63a3a 0%, #d45d5d 100%)",
    },
    "medium": {
        "fg": "#f0ca86",
        "bg": "rgba(212, 154, 58, 0.20)",
        "border": "rgba(224, 174, 84, 0.42)",
        "bar": "linear-gradient(90deg, #9d6f28 0%, #d9a043 100%)",
    },
    "low": {
        "fg": "#9ae0bd",
        "bg": "rgba(61, 155, 114, 0.20)",
        "border": "rgba(86, 184, 140, 0.40)",
        "bar": "linear-gradient(90deg, #2d7857 0%, #46a97c 100%)",
    },
    "neutral": {
        "fg": "#d7ccb6",
        "bg": "rgba(200, 162, 88, 0.14)",
        "border": "rgba(200, 162, 88, 0.30)",
        "bar": "linear-gradient(90deg, #8a6e3b 0%, #c8a258 100%)",
    },
}


def _inject_club_theme() -> None:
    """Inject the antique chess-club stylesheet once per rerun."""
    st.html(_CLUB_CSS)


def _render_board_image(
    svg_markup: str,
    max_width: int = 400,
    alt_text: str = "Chess board position",
    data_uri: str | None = None,
) -> None:
    """Render a styled antique board via base64 ``<img>`` so DOMPurify never strips SVG."""
    uri = data_uri if data_uri else svg_to_data_uri(svg_markup)
    if not uri:
        return
    st.html(
        f'<div class="chess-board-wrap">'
        f'<div class="chess-board-frame" style="max-width:{int(max_width)}px;">'
        f'<img class="chess-board-img" src="{uri}" alt="{escape(alt_text)}" />'
        f"</div></div>"
    )


def _queue_board_jump(game_id: str, ply: int) -> None:
    """Schedule a safe cross-game jump applied *before* the game selectbox renders."""
    st.session_state["pending_board_jump"] = (str(game_id), int(ply))


def _render_sidebar_scope_note(maia_status: dict[str, Any]) -> None:
    """Single compact scope & Chess.com note tucked cleanly into the sidebar."""
    with st.sidebar:
        st.markdown("### ♟️ Chess Club Notes")
        maia_dot = "🟢" if maia_status.get("available", False) else "🟡"
        maia_line = (
            "Human-move guide (Maia) is active."
            if maia_status.get("available", False)
            else "Human-move guide (Maia) is currently offline."
        )
        st.html(
            f"""
            <div class="club-sidebar-note">
              <div style="font-weight:700;color:#ead9b4;margin-bottom:6px;">
                Model Scope &amp; Chess.com Note
              </div>
              <p style="margin:0 0 8px 0;">
                Trained on Lichess games with clocks and computer evaluations. Treat
                results as a transparent screening guide for human review, never proof.
              </p>
              <p style="margin:0 0 8px 0;">
                For <strong>Chess.com</strong> lookups, ratings are translated by time
                control to an estimated Lichess peer level. When computer evals are
                missing, the report focuses on clock habits and Maia human-move agreement
                without inventing move scores.
              </p>
              <div style="font-size:0.78rem;color:#c9bda6;border-top:1px solid rgba(200,162,88,0.2);padding-top:6px;">
                {maia_dot} {escape(maia_line)}
              </div>
            </div>
            """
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
# Tab 1 Components (100% Jargon-Free for Chess Players)
# ---------------------------------------------------------------------------


def _render_verdict_card(report: dict[str, Any]) -> None:
    """Render a clean, confident dark walnut verdict card using consistent Elo display."""
    verdict = report["verdict"]
    st_cfg = _VERDICT_STYLE.get(verdict, _VERDICT_STYLE["Cleared"])
    # Single source of truth computed from elo_mapping (prevents raw->raw display bugs).
    elo_txt = str(report.get("rating_display") or report["elo_band_label"])
    n_g = int(report["n_games_used"])
    g_word = "game" if n_g == 1 else "games"
    score_pct = int(round(float(report["display_score"]) * 100))
    thr_pct = int(round(float(report["threshold_used"]) * 100))
    is_limited = bool(report.get("is_limited_eval", False))

    if is_limited:
        score_label = f"Clock-Only Pacing Score: <strong>{score_pct}%</strong>"
        mode_tag = (
            '<span class="club-pill" style="color:#e6d09c;background:rgba(200,162,88,0.14);'
            'border-color:rgba(200,162,88,0.34);margin-left:8px;">Clock-Only Screen</span>'
        )
    else:
        score_label = (
            f"Engine-like score: <strong>{score_pct}%</strong> "
            f"(review cutoff: {thr_pct}%)"
        )
        mode_tag = ""

    html = f"""
    <div class="club-card club-verdict-card" style="border-left:6px solid {st_cfg['accent']};">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
        <div class="club-serif" style="font-size:1.48rem;font-weight:700;color:{st_cfg['accent']};display:flex;align-items:center;flex-wrap:wrap;gap:4px;">
          <span>{st_cfg['emoji']} {escape(verdict)} &mdash; {escape(report['player'])}</span>
          {mode_tag}
        </div>
        <div class="club-meta-pill">
          {escape(elo_txt)} &nbsp;&middot;&nbsp; {n_g} {g_word} &nbsp;&middot;&nbsp; {score_label}
        </div>
      </div>
      <p style="margin:12px 0 0 0;font-size:1.02rem;line-height:1.58;color:#ece4d4;">
        {escape(report['explanation'])}
      </p>
    </div>
    """
    st.html(html)


def _render_signal_cards(signals: list[dict[str, Any]]) -> None:
    """Render ONLY active signal cards dynamically; every piece lives inside one card."""
    if not signals:
        return

    cols = st.columns(len(signals), gap="medium") if len(signals) > 1 else [st.container()]
    for col, sig in zip(cols, signals):
        sv = _SEVERITY_STYLE.get(sig.get("severity", "neutral"), _SEVERITY_STYLE["neutral"])
        gauge_pct = max(0, min(100, int(round(float(sig.get("gauge_pct", 0))))))
        gauge_lbl = str(sig.get("gauge_label") or "Signal strength")
        with col:
            st.html(
                f"""
                <div class="club-card club-signal-card">
                  <div>
                    <div style="margin-bottom:8px;">
                      <span class="club-pill" style="color:{sv['fg']};background:{sv['bg']};border-color:{sv['border']};">
                        {escape(sig['badge'])}
                      </span>
                    </div>
                    <div class="club-serif" style="font-size:1.12rem;font-weight:700;color:#f2e7d2;line-height:1.28;margin-bottom:10px;width:100%;">
                      {escape(sig['title'])}
                    </div>
                    <div style="font-size:0.9rem;color:#ece4d4;line-height:1.45;margin-bottom:4px;">
                      <strong style="color:#d9c28f;">Player:</strong> {escape(sig['player_metric_label'])}
                    </div>
                    <div style="font-size:0.83rem;color:#b8aa90;line-height:1.42;margin-bottom:10px;">
                      {escape(sig['peer_metric_label'])}
                    </div>
                  </div>
                  <div>
                    <div style="display:flex;justify-content:space-between;font-size:0.76rem;color:#bfb29a;">
                      <span>{escape(gauge_lbl)}</span>
                      <span style="font-weight:700;color:#eadfc8;">{gauge_pct}%</span>
                    </div>
                    <div class="club-gauge-track">
                      <div class="club-gauge-fill" style="width:{gauge_pct}%;background:{sv['bar']};"></div>
                    </div>
                    <div style="font-size:0.84rem;color:#c9bda6;line-height:1.45;margin-top:8px;">
                      {escape(sig['summary'])}
                    </div>
                  </div>
                </div>
                """
            )


def _fmt_sec(val: Any) -> str:
    try:
        f = float(val)
        return f"{f:.1f}s" if pd.notna(f) else "—"
    except (TypeError, ValueError):
        return "—"


def _render_clock_deep_dive(report: dict[str, Any]) -> None:
    """Deep plain-English clock breakdown: phases, time trouble, rhythm & deepest thinks."""
    ci = report.get("clock_insights") or {}
    phases = ci.get("phases") or {}
    if not phases:
        return

    tc_labels = ci.get("tc_labels") or []
    tc_note = f" ({', '.join(tc_labels)})" if tc_labels else ""
    st.subheader(f"Clock & Pacing Deep Dive{tc_note}")

    p_cols = st.columns(3, gap="medium")
    for col, (p_key, p_title, p_sub) in zip(
        p_cols,
        (
            ("opening", "Opening Pace", "Moves 1–8"),
            ("middlegame", "Middlegame Pace", "Moves 9–30"),
            ("endgame", "Endgame Pace", "Move 31+"),
        ),
    ):
        pdata = phases.get(p_key) or {}
        n_mv = int(pdata.get("n_moves", 0))
        with col:
            if n_mv > 0:
                avg_s = _fmt_sec(pdata.get("mean_sec"))
                med_s = _fmt_sec(pdata.get("median_sec"))
                detail = f"Typical: {med_s} &middot; {n_mv} moves"
            else:
                avg_s = "—"
                detail = "No moves reached this phase"
            st.html(
                f"""
                <div class="club-card club-phase-card">
                  <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.06em;color:#c8a258;font-weight:700;">
                    {escape(p_title)} &middot; <span style="color:#9a8d76;font-weight:500;">{escape(p_sub)}</span>
                  </div>
                  <div class="club-serif" style="font-size:1.55rem;font-weight:700;color:#f3e9d6;margin:4px 0 2px 0;">
                    {avg_s} <span style="font-size:0.84rem;font-family:sans-serif;color:#bfb29a;font-weight:400;">avg/move</span>
                  </div>
                  <div style="font-size:0.82rem;color:#b8aa90;">{detail}</div>
                </div>
                """
            )

    tt_info = ci.get("time_trouble") or {}
    cons = ci.get("consistency") or {}
    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        n_low = int(tt_info.get("n_low_time_moves", 0))
        n_games = int(tt_info.get("n_games", 1))
        g_low = int(tt_info.get("games_with_time_trouble", 0))
        min_clk = tt_info.get("min_clk_sec")
        low_med = tt_info.get("low_time_median_sec")
        norm_med = tt_info.get("normal_time_median_sec")
        if n_low > 0:
            pct_low = round(float(tt_info.get("pct_low_time_moves", 0.0)) * 100)
            pace_shift = ""
            if pd.notna(low_med) and pd.notna(norm_med):
                pace_shift = f" Moves under 30s took {low_med:.1f}s typical vs. {norm_med:.1f}s earlier."
            tt_body = (
                f"Reached under 30 seconds in <strong>{g_low} of {n_games}</strong> game(s) "
                f"({n_low} moves, {pct_low}% of all turns; lowest clock {_fmt_sec(min_clk)}).{pace_shift}"
            )
        else:
            lowest_txt = f" Lowest clock seen: {_fmt_sec(min_clk)}." if pd.notna(min_clk) else ""
            tt_body = (
                f"Never dipped under 30 seconds across {n_games} game(s) — comfortable clock management.{lowest_txt}"
            )
        st.html(
            f"""
            <div class="club-card club-phase-card">
              <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.06em;color:#d49a3a;font-weight:700;margin-bottom:4px;">
                Time-Trouble Habits (&lt;30s Left)
              </div>
              <div style="font-size:0.9rem;color:#ece4d4;line-height:1.48;">{tt_body}</div>
            </div>
            """
        )

    with c_right:
        ov_med = _fmt_sec(cons.get("overall_median_sec"))
        fast_s = _fmt_sec(cons.get("fastest_move_sec"))
        slow_s = _fmt_sec(cons.get("slowest_move_sec"))
        g_min = cons.get("per_game_mean_min")
        g_max = cons.get("per_game_mean_max")
        pct_over15 = round(float(cons.get("frac_over_15s", 0.0)) * 100) if pd.notna(cons.get("frac_over_15s")) else 0
        span_txt = (
            f" Average pace across games ranged from {_fmt_sec(g_min)} to {_fmt_sec(g_max)}/move."
            if int(tt_info.get("n_games", 1)) > 1 and pd.notna(g_min) and pd.notna(g_max)
            else ""
        )
        st.html(
            f"""
            <div class="club-card club-phase-card">
              <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.06em;color:#46a97c;font-weight:700;margin-bottom:4px;">
                Pacing Rhythm &amp; Range
              </div>
              <div style="font-size:0.9rem;color:#ece4d4;line-height:1.48;">
                Typical move took <strong>{ov_med}</strong> (range {fast_s} to {slow_s};
                {pct_over15}% of moves took 15s+).{span_txt}
              </div>
            </div>
            """
        )

    deep_thinks = ci.get("deepest_thinks") or []
    if deep_thinks:
        st.markdown("**Longest \"Deep Think\" Moments** *(click to jump straight to the board)*")
        d_cols = st.columns(min(len(deep_thinks), 5), gap="small")
        for idx, d in enumerate(deep_thinks[:5]):
            with d_cols[idx]:
                btn_lbl = f"⏱ {d['move_label']} · {d['think_time_sec']:.1f}s"
                if st.button(
                    btn_lbl,
                    key=f"deep_jump_{d['game_id']}_{d['ply']}_{idx}",
                    use_container_width=True,
                ):
                    _queue_board_jump(d["game_id"], int(d["ply"]))
                    st.rerun()
                st.caption(f"{d['phase']} vs {d['opponent'] or 'opp'}")


def _render_positional_maia_highlights(report: dict[str, Any]) -> None:
    """Show most surprising vs. most natural Maia choices when %eval is absent."""
    pm = report.get("positional_maia") or {}
    if not report.get("is_limited_eval") or not pm.get("available"):
        return

    surp = pm.get("most_surprising_moves") or []
    nat = pm.get("most_natural_moves") or []
    if not surp and not nat:
        return

    st.subheader("Maia Positional Spotlight (Natural vs. Surprising Moves)")
    col_s, col_n = st.columns(2, gap="medium")

    with col_s:
        st.markdown("**Most Surprising Choices** *(rare for rating peers)*")
        for idx, m in enumerate(surp):
            pct = round(float(m["maia_prob"]) * 100)
            top_txt = (
                f"Peers favored **{m['maia_top_san']}** ({round(float(m['maia_top_prob']) * 100)}%)"
                if m.get("maia_top_san") and pd.notna(m.get("maia_top_prob"))
                else "Uncommon peer choice"
            )
            st.html(
                f"""
                <div class="club-card club-standout-card" style="border-left:3px solid #d49a3a;">
                  <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                    <strong class="club-serif" style="font-size:1.0rem;">{escape(m['move_label'])}</strong>
                    <span class="club-pill" style="color:#f0ca86;background:rgba(212,154,58,0.18);border-color:rgba(224,174,84,0.38);">
                      {pct}% human likely
                    </span>
                  </div>
                  <div style="font-size:0.83rem;color:#bfb29a;margin-top:4px;">
                    {escape(top_txt.replace('**', ''))} &middot; {_fmt_sec(m.get('think_time_sec'))} think &middot; vs {escape(m.get('opponent') or 'opp')}
                  </div>
                </div>
                """
            )
            if st.button(
                f"Inspect {m['move_label']} on board",
                key=f"pm_surp_{m['game_id']}_{m['ply']}_{idx}",
                use_container_width=True,
            ):
                _queue_board_jump(m["game_id"], int(m["ply"]))
                st.rerun()

    with col_n:
        st.markdown("**Most Natural Choices** *(strong human instincts)*")
        for idx, m in enumerate(nat):
            pct = round(float(m["maia_prob"]) * 100)
            rank_lbl = f"#{int(m['maia_rank'])} human choice" if m.get("maia_rank") else "High peer match"
            st.html(
                f"""
                <div class="club-card club-standout-card" style="border-left:3px solid #46a97c;">
                  <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                    <strong class="club-serif" style="font-size:1.0rem;">{escape(m['move_label'])}</strong>
                    <span class="club-pill" style="color:#9ae0bd;background:rgba(61,155,114,0.18);border-color:rgba(86,184,140,0.38);">
                      {pct}% human likely
                    </span>
                  </div>
                  <div style="font-size:0.83rem;color:#bfb29a;margin-top:4px;">
                    {escape(rank_lbl)} &middot; {_fmt_sec(m.get('think_time_sec'))} think &middot; vs {escape(m.get('opponent') or 'opp')}
                  </div>
                </div>
                """
            )
            if st.button(
                f"Inspect {m['move_label']} on board",
                key=f"pm_nat_{m['game_id']}_{m['ply']}_{idx}",
                use_container_width=True,
            ):
                _queue_board_jump(m["game_id"], int(m["ply"]))
                st.rerun()


def _render_per_game_snapshot(report: dict[str, Any]) -> None:
    """Rich per-game snapshot table shown for both single- and multi-game lookups."""
    per_game = report.get("per_game") or []
    if not per_game:
        return

    is_limited = bool(report.get("is_limited_eval", False))
    st.subheader("Per-Game Snapshot")

    rows = []
    for idx, g in enumerate(per_game, start=1):
        opp_elo = g.get("opponent_elo")
        opp_txt = f"{g['opponent']} ({round(float(opp_elo))})" if pd.notna(opp_elo) else str(g["opponent"])
        avg_t = _fmt_sec(g.get("avg_think_sec"))
        row: dict[str, Any] = {
            "Game": f"#{idx}",
            "Time Control": g.get("time_control_display") or g.get("time_control", ""),
            "Side": g["color"].title(),
            "Opponent": opp_txt,
            "Result": g.get("player_result_label") or g.get("result", ""),
            "Moves": int(g.get("n_moves_total") or g.get("n_moves_post_open", 0)),
            "Avg Think": avg_t,
            "Longest Think": g.get("longest_think_label", "n/a"),
        }
        if is_limited:
            pm_n = int(g.get("positional_maia_n_scored", 0))
            if pm_n > 0 and pd.notna(g.get("positional_maia_top3_rate")):
                row["Maia Top-3 Match"] = f"{round(float(g['positional_maia_top3_rate']) * 100)}%"
            else:
                row["Maia Top-3 Match"] = "—"
            row["Moves <30s"] = int(g.get("low_time_moves_lt30", 0))
        else:
            crit_p = f"{g['crit_cpl_mean'] / 100.0:.2f}p" if pd.notna(g.get("crit_cpl_mean")) else "n/a"
            u1 = f"{round(g['frac_moves_under_1s'] * 100)}%" if pd.notna(g.get("frac_moves_under_1s")) else "n/a"
            mp = f"{round(g['maia_mean_prob'] * 100)}%" if pd.notna(g.get("maia_mean_prob")) else "n/a"
            row["Engine-Like Score"] = round(float(g["bot_score"]), 3)
            row["Moves <1s"] = u1
            row["Avg Pawn Loss"] = crit_p
            row["Human Move Match"] = mp
        rows.append(row)

    df_view = pd.DataFrame(rows)
    if len(per_game) > 1:
        if is_limited:
            chart_vals = [
                {
                    "Game": f"#{i}",
                    "Avg Think (s)": round(float(g["avg_think_sec"]), 1) if pd.notna(g.get("avg_think_sec")) else 0.0,
                }
                for i, g in enumerate(per_game, start=1)
            ]
            st.bar_chart(pd.DataFrame(chart_vals).set_index("Game"), height=175, color="#c8a258")
        else:
            chart_vals = [
                {"Game": f"#{i}", "Engine-Like Score": round(float(g["bot_score"]), 3)}
                for i, g in enumerate(per_game, start=1)
            ]
            st.bar_chart(pd.DataFrame(chart_vals).set_index("Game"), height=175, color="#c8a258")

    st.dataframe(df_view, hide_index=True, use_container_width=True)


def _render_top_moves(report: dict[str, Any]) -> None:
    """Render standout moves with responsive base64 antique chess boards."""
    moves = report.get("top_moves", [])
    if not moves:
        return

    heading = (
        f"Top {len(moves)} Standout Moments "
        f"({report['top_game_id']}, {report['top_game_color'].title()})"
        if report.get("is_limited_eval")
        else f"Top {len(moves)} Standout Turning-Point Moves "
        f"({report['top_game_id']}, {report['top_game_color'].title()})"
    )
    st.subheader(heading)
    cols = st.columns(len(moves), gap="medium")
    for idx, (col, m) in enumerate(zip(cols, moves)):
        with col:
            _render_board_image(
                svg_markup=m.get("board_svg", ""),
                data_uri=m.get("board_svg_data_uri", ""),
                max_width=340,
                alt_text=f"Position after {m['move_label']}",
            )
            detail_line = (
                f"<strong>Clock:</strong> {escape(m['think_time_label'])}"
                if report.get("is_limited_eval")
                else f"<strong>Move quality:</strong> {escape(m['eval_drop_label'])} &middot; "
                f"<strong>Clock:</strong> {escape(m['think_time_label'])}"
            )
            st.html(
                f"""
                <div class="club-card club-standout-card">
                  <div style="margin-bottom:4px;">
                    <span class="club-pill" style="color:#e6d09c;background:rgba(200,162,88,0.16);border-color:rgba(200,162,88,0.34);">
                      {escape(m['tag'])}
                    </span>
                  </div>
                  <div class="club-serif" style="font-size:1.12rem;font-weight:700;color:#f3e9d6;margin:4px 0;">
                    {escape(m['move_label'])}
                  </div>
                  <div style="font-size:0.86rem;color:#ece4d4;margin-bottom:4px;">{detail_line}</div>
                  <div style="font-size:0.82rem;color:#b8aa90;line-height:1.42;">{escape(m['maia_caption'])}</div>
                </div>
                """
            )
            if st.button(
                f"Open {m['move_label']} in Explorer",
                key=f"top_mv_jump_{m['game_id']}_{m['ply']}_{idx}",
                use_container_width=True,
            ):
                _queue_board_jump(m["game_id"], int(m["ply"]))
                st.rerun()


def _render_interactive_move_board(report: dict[str, Any]) -> None:
    """Interactive antique board at the bottom of Tab 1: click any standout or SAN move."""
    moves_by_id: dict[str, list[dict[str, Any]]] = report.get("game_moves_by_id") or {}
    if not moves_by_id:
        return

    st.divider()
    st.subheader("Interactive Move Explorer")
    st.caption(
        "Click any standout move, deepest think, or move button below (like e4 or d5) "
        "to update the board, highlight the last move, and read a plain-English note."
    )

    per_game = report.get("per_game") or []
    game_options = [g["game_id"] for g in per_game if g["game_id"] in moves_by_id]
    if not game_options:
        game_options = list(moves_by_id.keys())

    default_gid = report["top_game_id"] if report["top_game_id"] in game_options else game_options[0]
    meta_by_id = {g["game_id"]: g for g in per_game}

    # Apply any cross-game jump request *before* instantiating the selectbox widget.
    pending_jump = st.session_state.pop("pending_board_jump", None)
    if pending_jump is not None:
        j_gid, j_ply = pending_jump
        if j_gid in game_options:
            st.session_state["interactive_game_select"] = j_gid
            st.session_state["interactive_board_sig"] = f"{report['player']}|{j_gid}"
            st.session_state["interactive_selected_ply"] = int(j_ply)

    top_bar_l, top_bar_r = st.columns([3, 1], vertical_alignment="bottom")
    with top_bar_l:
        if len(game_options) > 1:
            if st.session_state.get("interactive_game_select") not in game_options:
                st.session_state["interactive_game_select"] = default_gid
            selected_gid = st.selectbox(
                "Game to explore",
                options=game_options,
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
        board_size=420,
        default_to_critical=True,
        maia_available=bool(report.get("maia_available", False)),
        selected_player=report["player"],
    )
    active_ply = board_state["selected_ply"]
    st.session_state["interactive_selected_ply"] = active_ply

    col_board, col_moves = st.columns([1.08, 1.0], gap="large")

    with col_board:
        _render_board_image(
            svg_markup=board_state.get("board_svg", ""),
            data_uri=board_state.get("board_svg_data_uri", ""),
            max_width=430,
            alt_text=f"Board after {board_state['move_label']}",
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
                f"<div class='club-serif' style='text-align:center;font-weight:700;font-size:1.15rem;color:#f3e9d6;'>"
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

        st.html(
            f"""
            <div class="club-card club-move-note">
              <strong style="color:#e0c381;">Move Note &mdash; {escape(board_state['move_label'])}:</strong>
              {escape(board_state['move_note'])}
            </div>
            """
        )

    with col_moves:
        key_moves = [m for m in game_moves if m.get("is_top_move")]
        if not key_moves:
            key_moves = [m for m in game_moves if m.get("is_sharp_critical") or m.get("is_deep_think")][:6]
        if key_moves:
            st.markdown("**Key Moments**")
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
        move_pairs: dict[int, dict[str, dict[str, Any]]] = {}
        for mv in game_moves:
            m_no = int(mv["move_no"])
            slot = "w" if mv["is_white"] else "b"
            move_pairs.setdefault(m_no, {})[slot] = mv

        with st.container(height=360):
            for m_no in sorted(move_pairs.keys()):
                pair = move_pairs[m_no]
                c_num, c_w, c_b = st.columns([0.48, 1.2, 1.2], vertical_alignment="center")
                with c_num:
                    st.markdown(
                        f"<span style='color:#9a8d76;font-weight:600;'>{m_no}.</span>",
                        unsafe_allow_html=True,
                    )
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
        badge internally, and games without `%eval` stay unmarked in **Experimental / Limited (Clock-Only)**
        mode while running descriptive positional Maia checks without fabricating evaluations.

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
    _inject_club_theme()
    bundle, maia_scorer, maia_status = load_runtime_resources()
    _render_sidebar_scope_note(maia_status)

    st.title("♟️ Chess BOT Detector (v2.5)")
    st.caption(
        "Plain-English screening for engine-like vs. human play using clock habits, "
        "rating-adjusted accuracy, and Maia human-move insight."
    )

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
                    st.session_state.pop("pending_board_jump", None)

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
                        st.session_state.pop("pending_board_jump", None)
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
                    "Leave unchecked for a fast pacing + Maia human-move report. "
                    "Check only if Stockfish is installed locally."
                ),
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
                        st.session_state.pop("pending_board_jump", None)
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
                st.session_state.pop("pending_board_jump", None)
                st.session_state["active_error"] = (
                    None if pgn_data.strip() else "Please upload a .pgn file or paste PGN text first."
                )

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

                # Only surface genuine skipped-game warnings above the verdict card;
                # routine missing-%eval context is handled cleanly by the sidebar note + 1-line bottom tip.
                for w in result.get("warnings", []):
                    if "do not include computer move evaluations" not in w.lower():
                        st.warning(w)

                active_report = build_plain_english_report(result, bundle)
                _render_verdict_card(active_report)
                _render_signal_cards(active_report["signals"])
                _render_clock_deep_dive(active_report)
                _render_positional_maia_highlights(active_report)
                _render_per_game_snapshot(active_report)
                _render_top_moves(active_report)
                _render_interactive_move_board(active_report)

                if active_report.get("is_limited_eval"):
                    st.html(
                        '<div class="club-tip-line">'
                        "Tip: upload a PGN with computer evaluations (<code>%eval</code>) — or run optional "
                        "local Stockfish — to unlock move-accuracy checks alongside these clock and Maia insights."
                        "</div>"
                    )

    with tab_how:
        _render_benchmarks_tab(active_report)


if __name__ == "__main__":
    main()
