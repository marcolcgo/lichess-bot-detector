"""Account-level Bayesian log-odds rollup, low-FPR multi-game evaluation, and
pure-Python inline SVG plotting for v2.5 unseen-account screening.

Statistical framing:
- Given calibrated single-game probabilities ``p_1, ..., p_k`` for an unseen
  account and the **training-split** class prior ``p_0``:
      ell_i = logit(clip(p_i, eps, 1 - eps))
      ell_0 = logit(clip(p_0, eps, 1 - eps))
      L_acct = ell_0 + damping * sum(ell_i - ell_0)
      P_acct = sigmoid(L_acct)
- Notice why this obeys exact Bayesian odds accumulation:
  * At ``k = 1`` with ``damping = 1.0``, ``P_acct == p_1`` (after clipping).
  * Repeated games *above* the train prior reinforce BOT log-odds; repeated
    games *below* the train prior reinforce human log-odds.
  * ``damping`` in ``(0, 1]`` softens correlated-game overconfidence if desired.
- Leakage rule: ``prior_prob`` comes strictly from ``train``; decision thresholds
  are tuned strictly on ``val`` and applied frozen to unseen ``test`` accounts.
"""

from __future__ import annotations

from collections.abc import Sequence
from html import escape
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score

from src.v2_features import (
    EloBandIPRNormalizer,
    _fmt_num,
    annotate_move_eval_signals,
    select_anomalous_moves,
)
from src.v2_robustness import compute_recall_at_max_fpr


def _logit(p: np.ndarray | float, eps: float = 1e-4) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray | float) -> np.ndarray:
    xa = np.clip(np.asarray(x, dtype=float), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-xa))


def _mode_band(s: pd.Series) -> str:
    modes = s.mode()
    return str(modes.iloc[0]) if not modes.empty else "unknown"


def aggregate_account_scores(
    pg_scored_df: pd.DataFrame,
    prior_prob: float,
    score_col: str = "bot_score",
    username_col: str = "player_username",
    max_games: int | None = None,
    eps: float = 1e-4,
    damping: float = 1.0,
    random_state: int | None = None,
) -> pd.DataFrame:
    """Combine calibrated single-game probabilities per username via log-odds rollup.

    Returns one row per unique account with ``account_log_odds``, ``account_prob``,
    game counts, mean/max single-game probabilities, true label (when available),
    primary Elo band, and ``is_human_mimic_bot`` flag.
    """
    if username_col not in pg_scored_df.columns:
        raise ValueError(f"Column {username_col!r} is required for account rollup.")
    if score_col not in pg_scored_df.columns:
        raise ValueError(f"Column {score_col!r} is required for account rollup.")
    if not (0.0 < prior_prob < 1.0):
        raise ValueError(f"prior_prob must lie in (0, 1); got {prior_prob}.")

    work = pg_scored_df.copy()
    if "game_id" in work.columns:
        work = work.sort_values(["game_id"] + (["color"] if "color" in work.columns else []))

    rng = np.random.default_rng(random_state) if random_state is not None else None
    ell_0 = float(_logit(prior_prob, eps=eps))

    rows: list[dict[str, Any]] = []
    for user, grp in work.groupby(username_col, sort=False):
        n_avail = len(grp)
        if max_games is not None and n_avail > max_games:
            if rng is not None:
                pick = rng.choice(n_avail, size=max_games, replace=False)
                sub = grp.iloc[pick]
            else:
                sub = grp.iloc[:max_games]
        else:
            sub = grp

        probs = sub[score_col].to_numpy(dtype=float)
        valid_probs = probs[np.isfinite(probs)]
        if len(valid_probs) == 0:
            continue

        ells = _logit(valid_probs, eps=eps)
        acct_log_odds = float(ell_0 + damping * np.sum(ells - ell_0))
        acct_prob = float(_sigmoid(acct_log_odds))

        row: dict[str, Any] = {
            username_col: user,
            "n_games_available": int(n_avail),
            "n_games_used": int(len(valid_probs)),
            "account_log_odds": acct_log_odds,
            "mean_log_odds": float(np.mean(ells)),
            "account_prob": acct_prob,
            "mean_game_prob": float(np.mean(valid_probs)),
            "max_game_prob": float(np.max(valid_probs)),
        }
        if "is_bot" in sub.columns:
            row["true_is_bot"] = int(sub["is_bot"].max())
        elif "true_is_bot" in sub.columns:
            row["true_is_bot"] = int(sub["true_is_bot"].max())
        if "elo_band" in sub.columns:
            row["primary_elo_band"] = _mode_band(sub["elo_band"])
        elif "primary_elo_band" in sub.columns:
            row["primary_elo_band"] = _mode_band(sub["primary_elo_band"])
        if "is_human_mimic_bot" in sub.columns:
            row["is_human_mimic_bot"] = bool(
                sub["is_human_mimic_bot"].fillna(False).astype(bool).max()
                and row.get("true_is_bot", 0) == 1
            )
        else:
            row["is_human_mimic_bot"] = False

        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["account_prob", "n_games_used"], ascending=[False, False]).reset_index(drop=True)


def tune_rollup_threshold_at_2500_fpr(
    val_acct_df: pd.DataFrame,
    target_fpr: float = 0.01,
    score_col: str = "account_prob",
    target_col: str = "true_is_bot",
    band_col: str = "primary_elo_band",
) -> tuple[float, float, float]:
    """Tune account threshold strictly on ``val`` targeting <= ``target_fpr`` on 2500+ humans.

    Returns ``(threshold, achieved_val_2500_fpr, achieved_val_recall)``.
    Falls back to overall human FPR only if validation has zero 2500+ human accounts.
    """
    y_all = val_acct_df[target_col].to_numpy(dtype=int)
    s_all = val_acct_df[score_col].to_numpy(dtype=float)

    mask_25 = (val_acct_df[band_col].astype(str) == "2500+").to_numpy()
    hum_25_mask = mask_25 & (y_all == 0)
    if hum_25_mask.sum() == 0:
        hum_ref_mask = y_all == 0
    else:
        hum_ref_mask = hum_25_mask

    n_hum_ref = int(hum_ref_mask.sum())
    n_pos = int((y_all == 1).sum())
    if n_hum_ref == 0 or n_pos == 0:
        return 1.0, 0.0, 0.0

    # Unique candidate cutoffs drawn strictly from validation scores (plus slight upper bound).
    max_fp = int(np.floor(target_fpr * n_hum_ref))
    hum_scores_desc = np.sort(s_all[hum_ref_mask])[::-1]
    if max_fp == 0:
        thr = float(hum_scores_desc[0] + 1e-12)
    elif max_fp >= n_hum_ref:
        thr = float(np.min(s_all))
    else:
        # Strict cutoff just above the (max_fp + 1)-th highest 2500+ human score.
        thr = float(hum_scores_desc[max_fp] + 1e-12)

    val_fpr = float((s_all[hum_ref_mask] >= thr).mean())
    val_rec = float((s_all[y_all == 1] >= thr).mean())
    return thr, val_fpr, val_rec


def tune_rollup_damping_on_val(
    val_scored_df: pd.DataFrame,
    prior_prob: float,
    alpha_grid: Sequence[float] = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00),
    n_values: Sequence[int] = (3, 5, 10),
    target_2500_fpr: float = 0.01,
    score_col: str = "bot_score",
    exclude_mimic_bots: bool = False,
) -> tuple[float, pd.DataFrame]:
    """Tune the log-odds damping factor ``alpha`` strictly on ``val`` unseen accounts.

    Why damping matters:
    - Under naive independence (``alpha = 1.0``), a fast human with correlated style
      quirks across 5-10 games can compound moderate single-game log-odds into a
      near-1.0 false positive.
    - Damping (``0.3 <= alpha <= 1.0``) scales the per-game log-odds increment
      ``L_acct = ell_0 + alpha * sum(ell_i - ell_0)``, preventing correlated human
      quirks from saturating while allowing genuine BOT evidence to accumulate.

    Selection strictly uses ``val`` accounts (never touching ``test``), balancing
    mean PR-AUC, mean BOT recall @ <= ``target_2500_fpr`` on 2500+ humans, and
    multi-game probability calibration (Brier score at max N).
    """
    val_sub = _filter_mimic_bots(val_scored_df, exclude_mimic_bots)
    eval_ns = tuple(int(n) for n in n_values)
    max_n = max(eval_ns)

    rows: list[dict[str, Any]] = []
    for alpha in alpha_grid:
        a = float(alpha)
        pr_list: list[float] = []
        rec_list: list[float] = []
        brier_max_n = float("nan")
        max_2500_hum_prob = float("nan")
        mean_bot_prob = float("nan")

        for n in eval_ns:
            va_acct = aggregate_account_scores(
                val_sub, prior_prob=prior_prob, score_col=score_col, max_games=n, damping=a
            )
            yv = va_acct["true_is_bot"].to_numpy(dtype=int)
            sp = va_acct["account_prob"].to_numpy(dtype=float)
            pr = float(average_precision_score(yv, sp)) if len(np.unique(yv)) == 2 else float("nan")
            _, _, v_rec = tune_rollup_threshold_at_2500_fpr(va_acct, target_fpr=target_2500_fpr)
            if np.isfinite(pr):
                pr_list.append(pr)
            rec_list.append(v_rec)

            if n == max_n:
                brier_max_n = float(brier_score_loss(yv, sp))
                h25 = (va_acct["primary_elo_band"].astype(str) == "2500+") & (va_acct["true_is_bot"] == 0)
                if h25.any():
                    max_2500_hum_prob = float(va_acct.loc[h25, "account_prob"].max())
                if (yv == 1).any():
                    mean_bot_prob = float(sp[yv == 1].mean())

        mean_pr = float(np.mean(pr_list)) if pr_list else 0.0
        mean_rec = float(np.mean(rec_list)) if rec_list else 0.0
        # Composite validation score: prioritize ranking + <=1% 2500+ FPR recall, reward calibrated Brier.
        sel_score = 0.50 * mean_pr + 0.35 * mean_rec - 0.15 * (brier_max_n if np.isfinite(brier_max_n) else 0.0)
        rows.append(
            {
                "alpha": round(a, 2),
                "val_mean_pr_auc": round(mean_pr, 4),
                "val_mean_rec@1%_2500_fpr": round(mean_rec, 4),
                f"val_brier_n{max_n}": round(brier_max_n, 4) if np.isfinite(brier_max_n) else float("nan"),
                f"val_2500_max_hum_prob_n{max_n}": round(max_2500_hum_prob, 4) if np.isfinite(max_2500_hum_prob) else float("nan"),
                f"val_bot_mean_prob_n{max_n}": round(mean_bot_prob, 4) if np.isfinite(mean_bot_prob) else float("nan"),
                "selection_score": round(sel_score, 4),
            }
        )

    sweep_df = (
        pd.DataFrame(rows)
        .sort_values(["selection_score", f"val_brier_n{max_n}", "alpha"], ascending=[False, True, True])
        .reset_index(drop=True)
    )
    best_alpha = float(sweep_df.iloc[0]["alpha"])
    return best_alpha, sweep_df


def _filter_mimic_bots(df: pd.DataFrame, exclude_mimic_bots: bool) -> pd.DataFrame:
    if not exclude_mimic_bots or "is_human_mimic_bot" not in df.columns:
        return df
    return df[~df["is_human_mimic_bot"].fillna(False).astype(bool)].reset_index(drop=True)


def evaluate_observed_rollup_across_n(
    val_scored_df: pd.DataFrame,
    test_scored_df: pd.DataFrame,
    prior_prob: float,
    n_values: Sequence[int] = (1, 3, 5, 10),
    target_2500_fpr: float = 0.01,
    model_label: str = "model",
    score_col: str = "bot_score",
    exclude_mimic_bots: bool = False,
    damping: float = 1.0,
) -> pd.DataFrame:
    """Evaluate natural observed unseen accounts (each capped at <= N real games).

    Threshold is tuned strictly on ``val`` unseen accounts and applied frozen to
    ``test`` unseen accounts. Zero synthetic pooling is performed here.
    """
    val_sub = _filter_mimic_bots(val_scored_df, exclude_mimic_bots)
    test_sub = _filter_mimic_bots(test_scored_df, exclude_mimic_bots)

    rows: list[dict[str, Any]] = []
    for n in n_values:
        va_acct = aggregate_account_scores(
            val_sub, prior_prob=prior_prob, score_col=score_col, max_games=n, damping=damping
        )
        te_acct = aggregate_account_scores(
            test_sub, prior_prob=prior_prob, score_col=score_col, max_games=n, damping=damping
        )
        thr, val_25_fpr, val_rec = tune_rollup_threshold_at_2500_fpr(
            va_acct, target_fpr=target_2500_fpr
        )

        yt = te_acct["true_is_bot"].to_numpy(dtype=int)
        sp = te_acct["account_prob"].to_numpy(dtype=float)
        yp = (sp >= thr).astype(int)

        hum_25 = (te_acct["primary_elo_band"].astype(str) == "2500+") & (te_acct["true_is_bot"] == 0)
        hum_all = te_acct["true_is_bot"] == 0
        test_25_fpr = float(yp[hum_25.to_numpy()].mean()) if hum_25.any() else float("nan")
        test_all_fpr = float(yp[hum_all.to_numpy()].mean()) if hum_all.any() else float("nan")
        test_pr_auc = float(average_precision_score(yt, sp)) if len(np.unique(yt)) == 2 else float("nan")
        base_rate = float(yt.mean())

        rows.append(
            {
                "model": model_label,
                "cohort": "excl_mimic" if exclude_mimic_bots else "all_bots",
                "N": int(n),
                "n_bot_users": int((yt == 1).sum()),
                "n_human_users": int((yt == 0).sum()),
                "n_2500_human": int(hum_25.sum()),
                "dummy_pr_auc": round(base_rate, 4),
                "test_pr_auc": round(test_pr_auc, 4),
                "test_rec@1%_2500_fpr": round(float(recall_score(yt, yp, zero_division=0)), 4),
                "test_2500_fpr": round(test_25_fpr, 4) if np.isfinite(test_25_fpr) else float("nan"),
                "test_all_fpr": round(test_all_fpr, 4),
                "test_precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
                "test_f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
                "val_threshold": round(thr, 4),
                "val_2500_fpr": round(val_25_fpr, 4),
                "val_recall": round(val_rec, 4),
            }
        )
    return pd.DataFrame(rows)


def _sample_fixed_n_panel_probs(
    scored_df: pd.DataFrame,
    n_games: int,
    prior_prob: float,
    score_col: str,
    damping: float,
    eps: float,
    rng: np.random.Generator,
    human_panels_per_band: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate one fixed-``N`` panel draw strictly within a single split.

    - For each unseen BOT account: sample ``N`` games from *that same BOT*
      (without replacement if it has >= N games, else bootstrap with replacement).
    - For human accounts in each Elo band (including ``2500+``): draw ``N``-game
      human panels from that split's same Elo band so ``N = 10`` remains well-powered
      even when individual human accounts have < 10 games in the raw sample.
    """
    ell_0 = float(_logit(prior_prob, eps=eps))
    probs_out: list[float] = []
    y_out: list[int] = []
    band_out: list[str] = []

    bot_df = scored_df[scored_df["is_bot"] == 1]
    for _, grp in bot_df.groupby("player_username", sort=False):
        p_vals = grp[score_col].to_numpy(dtype=float)
        p_vals = p_vals[np.isfinite(p_vals)]
        if len(p_vals) == 0:
            continue
        replace = len(p_vals) < n_games
        draw = rng.choice(p_vals, size=n_games, replace=replace)
        ells = _logit(draw, eps=eps)
        acct_p = float(_sigmoid(ell_0 + damping * np.sum(ells - ell_0)))
        probs_out.append(acct_p)
        y_out.append(1)
        band_out.append(_mode_band(grp["elo_band"]) if "elo_band" in grp.columns else "unknown")

    hum_df = scored_df[scored_df["is_bot"] == 0]
    for band, n_panels in human_panels_per_band.items():
        b_vals = hum_df.loc[hum_df["elo_band"].astype(str) == band, score_col].to_numpy(dtype=float)
        b_vals = b_vals[np.isfinite(b_vals)]
        if len(b_vals) == 0 or n_panels <= 0:
            continue
        # Sample (n_panels, n_games) matrix from this split's same-band human pool.
        draws = rng.choice(b_vals, size=(n_panels, n_games), replace=True)
        ells = _logit(draws, eps=eps)
        acct_p = _sigmoid(ell_0 + damping * np.sum(ells - ell_0, axis=1))
        probs_out.extend(acct_p.tolist())
        y_out.extend([0] * n_panels)
        band_out.extend([band] * n_panels)

    return np.asarray(probs_out, dtype=float), np.asarray(y_out, dtype=int), np.asarray(band_out, dtype=object)


def evaluate_fixed_n_panel_rollup(
    val_scored_df: pd.DataFrame,
    test_scored_df: pd.DataFrame,
    prior_prob: float,
    n_values: Sequence[int] = (1, 3, 5, 10),
    n_repeats: int = 200,
    target_2500_fpr: float = 0.01,
    model_label: str = "model",
    score_col: str = "bot_score",
    exclude_mimic_bots: bool = False,
    damping: float = 1.0,
    eps: float = 1e-4,
    random_state: int = 42,
) -> pd.DataFrame:
    """Monte-Carlo fixed-``N`` panel rollup strictly within unseen ``val`` and ``test``.

    Reports mean & SD of **Recall @ <= 1% 2500+ Human FPR** and **PR-AUC** across
    ``N = 1, 3, 5, 10``. Explicitly complements ``evaluate_observed_rollup_across_n``
    when the raw dataset lacks many 10-game human accounts in ``val``/``test``.
    """
    val_sub = _filter_mimic_bots(val_scored_df, exclude_mimic_bots)
    test_sub = _filter_mimic_bots(test_scored_df, exclude_mimic_bots)

    # Panel counts match each split's real Elo-band human proportions (min 200 in 2500+ for 1% FPR resolution).
    def _band_panel_targets(df: pd.DataFrame) -> dict[str, int]:
        h_counts = df[df["is_bot"] == 0].groupby("elo_band").size().to_dict()
        targets = {str(b): max(100, int(c)) for b, c in h_counts.items()}
        if "2500+" in targets:
            targets["2500+"] = max(300, targets["2500+"])
        return targets

    val_targets = _band_panel_targets(val_sub)
    test_targets = _band_panel_targets(test_sub)

    rng = np.random.default_rng(random_state)
    rows: list[dict[str, Any]] = []

    for n in n_values:
        pr_aucs: list[float] = []
        rec_at_1: list[float] = []
        fpr_25_list: list[float] = []
        base_rates: list[float] = []
        rec_oracle_1: list[float] = []

        for _ in range(n_repeats):
            vp, vy, vb = _sample_fixed_n_panel_probs(
                val_sub, n, prior_prob, score_col, damping, eps, rng, val_targets
            )
            tp, ty, tb = _sample_fixed_n_panel_probs(
                test_sub, n, prior_prob, score_col, damping, eps, rng, test_targets
            )
            if len(np.unique(ty)) < 2:
                continue

            # Tune cutoff strictly on val 2500+ human panels (<= 1% FPR).
            v_hum25 = (vb == "2500+") & (vy == 0)
            v_scores = vp[v_hum25] if v_hum25.any() else vp[vy == 0]
            max_fp = int(np.floor(target_2500_fpr * len(v_scores)))
            desc = np.sort(v_scores)[::-1]
            thr = float(desc[0] + 1e-12) if max_fp == 0 else float(desc[min(max_fp, len(desc) - 1)] + 1e-12)

            # Evaluate frozen threshold on unseen test panels.
            t_hum25 = (tb == "2500+") & (ty == 0)
            t_pred = (tp >= thr).astype(int)
            pr_aucs.append(float(average_precision_score(ty, tp)))
            base_rates.append(float(ty.mean()))
            rec_at_1.append(float(t_pred[ty == 1].mean()))
            if t_hum25.any():
                fpr_25_list.append(float(t_pred[t_hum25].mean()))

            # Also track oracle test-curve recall @ <= 1% 2500+ FPR for threshold-shift diagnostic.
            t_sub_mask = t_hum25 | (ty == 1)
            r_or, _ = compute_recall_at_max_fpr(ty[t_sub_mask], tp[t_sub_mask], max_fpr=target_2500_fpr)
            rec_oracle_1.append(r_or)

        rows.append(
            {
                "model": model_label,
                "cohort": "excl_mimic" if exclude_mimic_bots else "all_bots",
                "N": int(n),
                "dummy_pr_auc": round(float(np.mean(base_rates)), 4),
                "pr_auc_mean": round(float(np.mean(pr_aucs)), 4),
                "pr_auc_std": round(float(np.std(pr_aucs)), 4),
                "rec@1%_2500_fpr_mean": round(float(np.mean(rec_at_1)), 4),
                "rec@1%_2500_fpr_std": round(float(np.std(rec_at_1)), 4),
                "test_2500_fpr_mean": round(float(np.mean(fpr_25_list)), 4) if fpr_25_list else float("nan"),
                "curve_rec@1%_2500_fpr": round(float(np.mean(rec_oracle_1)), 4),
            }
        )

    return pd.DataFrame(rows)


def render_rollup_svg_charts(
    fixed_n_df: pd.DataFrame,
    title_suffix: str = "(Fixed-N Unseen-Account Panels, R=200)",
) -> str:
    """Render two crisp side-by-side inline SVG charts (no matplotlib dependency).

    Left panel : Recall @ <= 1% 2500+ Human FPR across N = 1, 3, 5, 10
    Right panel: PR-AUC across N = 1, 3, 5, 10 (with Dummy base-rate dashed line)
    """
    palette = [
        ("#1d4ed8", "solid"),   # blue
        ("#059669", "solid"),   # emerald
        ("#d97706", "6,4"),     # amber dashed
        ("#7c3aed", "6,4"),     # purple dashed
        ("#dc2626", "2,3"),     # red dotted
    ]

    series_keys: list[tuple[str, str]] = list(
        fixed_n_df[["model", "cohort"]].drop_duplicates().itertuples(index=False, name=None)
    )
    n_vals = sorted(fixed_n_df["N"].unique().tolist())

    W, H = 980, 390
    panel_w, panel_h = 410, 240
    top_y = 66
    left_xs = [65, 540]

    def _x_pos(n: int, x0: int) -> float:
        idx = n_vals.index(n)
        span = max(1, len(n_vals) - 1)
        return x0 + (idx / span) * (panel_w - 40) + 20

    def _y_pos(val: float, y_min: float, y_max: float) -> float:
        frac = (val - y_min) / max(1e-9, y_max - y_min)
        frac = max(0.0, min(1.0, frac))
        return top_y + panel_h - frac * panel_h

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'style="width:100%;max-width:{W}px;height:auto;background:#ffffff;'
        f'border:1px solid #e5e7eb;border-radius:8px;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;">',
        f'<text x="{W/2:.0f}" y="26" text-anchor="middle" font-size="14" font-weight="700" fill="#111827">'
        f'Multi-Game Unseen-Account Rollup {escape(title_suffix)}</text>',
    ]

    panels = [
        (left_xs[0], "Recall @ ≤1% 2500+ Human FPR", "rec@1%_2500_fpr_mean", "rec@1%_2500_fpr_std", 0.0, 1.0, False),
        (left_xs[1], "PR-AUC (vs. Dummy Base Rate)", "pr_auc_mean", "pr_auc_std", 0.0, 1.0, True),
    ]

    for x0, p_title, y_col, sd_col, y_min, y_max, show_dummy in panels:
        svg.append(
            f'<text x="{x0 + panel_w/2:.0f}" y="{top_y - 12}" text-anchor="middle" '
            f'font-size="12" font-weight="600" fill="#1f2937">{escape(p_title)}</text>'
        )
        # Background gridlines & y-axis labels.
        for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            yy = _y_pos(tick, y_min, y_max)
            svg.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+panel_w}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
            svg.append(
                f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="#6b7280">{tick:.1f}</text>'
            )
        # Axes.
        svg.append(f'<line x1="{x0}" y1="{top_y}" x2="{x0}" y2="{top_y+panel_h}" stroke="#374151" stroke-width="1.2"/>')
        svg.append(f'<line x1="{x0}" y1="{top_y+panel_h}" x2="{x0+panel_w}" y2="{top_y+panel_h}" stroke="#374151" stroke-width="1.2"/>')

        # X-axis ticks.
        for n in n_vals:
            xx = _x_pos(n, x0)
            svg.append(f'<line x1="{xx:.1f}" y1="{top_y+panel_h}" x2="{xx:.1f}" y2="{top_y+panel_h+5}" stroke="#374151" stroke-width="1"/>')
            svg.append(
                f'<text x="{xx:.1f}" y="{top_y+panel_h+19}" text-anchor="middle" font-size="11" fill="#374151">N={n}</text>'
            )
        svg.append(
            f'<text x="{x0 + panel_w/2:.0f}" y="{top_y+panel_h+37}" text-anchor="middle" font-size="11" fill="#4b5563">Games per unseen account (N)</text>'
        )

        # Dummy baseline dashed line on PR-AUC panel.
        if show_dummy and "dummy_pr_auc" in fixed_n_df.columns:
            dummy_val = float(fixed_n_df["dummy_pr_auc"].mean())
            dy = _y_pos(dummy_val, y_min, y_max)
            svg.append(
                f'<line x1="{x0}" y1="{dy:.1f}" x2="{x0+panel_w}" y2="{dy:.1f}" '
                f'stroke="#9ca3af" stroke-width="1.4" stroke-dasharray="4,4"/>'
            )
            svg.append(
                f'<text x="{x0+panel_w-4}" y="{dy-5:.1f}" text-anchor="end" font-size="9.5" fill="#6b7280">'
                f'Dummy ({dummy_val:.3f})</text>'
            )

        # Plot each model x cohort line with subtle SD error bars.
        for s_idx, (m_name, cohort) in enumerate(series_keys):
            color, dash = palette[s_idx % len(palette)]
            sub = fixed_n_df[(fixed_n_df["model"] == m_name) & (fixed_n_df["cohort"] == cohort)].sort_values("N")
            if sub.empty:
                continue
            pts = []
            # Use dict records instead of itertuples because column names contain '@' and '%'.
            for row in sub.to_dict("records"):
                xx = _x_pos(int(row["N"]), x0)
                val = float(row[y_col])
                sd = float(row[sd_col]) if sd_col in row else 0.0
                yy = _y_pos(val, y_min, y_max)
                pts.append(f"{xx:.1f},{yy:.1f}")
                if sd > 0:
                    y_hi = _y_pos(min(y_max, val + sd), y_min, y_max)
                    y_lo = _y_pos(max(y_min, val - sd), y_min, y_max)
                    svg.append(
                        f'<line x1="{xx:.1f}" y1="{y_hi:.1f}" x2="{xx:.1f}" y2="{y_lo:.1f}" '
                        f'stroke="{color}" stroke-opacity="0.35" stroke-width="1.5"/>'
                    )
                svg.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.6" fill="{color}"/>')
                # Label first and last N directly to reduce clutter.
                if int(row["N"]) in (n_vals[0], n_vals[-1]):
                    y_lbl = yy - 8 if s_idx % 2 == 0 else yy + 14
                    y_lbl = max(top_y + 10, min(top_y + panel_h - 4, y_lbl))
                    svg.append(
                        f'<text x="{xx:.1f}" y="{y_lbl:.1f}" text-anchor="middle" font-size="9.5" '
                        f'font-weight="600" fill="{color}">{val:.2f}</text>'
                    )

            dash_attr = "" if dash == "solid" else f' stroke-dasharray="{dash}"'
            svg.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2.2"{dash_attr} points="{" ".join(pts)}"/>'
            )

    # Bottom legend.
    leg_y = H - 22
    leg_step = (W - 80) / max(1, len(series_keys))
    for s_idx, (m_name, cohort) in enumerate(series_keys):
        color, dash = palette[s_idx % len(palette)]
        lx = 45 + s_idx * leg_step
        dash_attr = "" if dash == "solid" else f' stroke-dasharray="{dash}"'
        cohort_lbl = "excl. mimic BOTs" if cohort == "excl_mimic" else "all BOTs"
        svg.append(f'<line x1="{lx:.1f}" y1="{leg_y-4}" x2="{lx+24:.1f}" y2="{leg_y-4}" stroke="{color}" stroke-width="2.4"{dash_attr}/>')
        svg.append(f'<circle cx="{lx+12:.1f}" cy="{leg_y-4}" r="3" fill="{color}"/>')
        svg.append(
            f'<text x="{lx+30:.1f}" y="{leg_y}" font-size="10.5" fill="#1f2937">{escape(m_name)} ({escape(cohort_lbl)})</text>'
        )

    svg.append("</svg>")
    return "\n".join(svg)


def format_account_report(
    username: str,
    user_pg_df: pd.DataFrame,
    moves_df: pd.DataFrame,
    prior_prob: float,
    damping_alpha: float,
    account_threshold: float,
    ipr_normalizer: EloBandIPRNormalizer,
    timing_ref: dict[str, dict[str, float]],
    inv_complexity_normalizer: EloBandIPRNormalizer | None = None,
    score_col: str = "bot_score",
    max_games: int = 10,
    top_k_moves: int = 3,
) -> str:
    """Render a UI-ready multi-game account diagnostic report for one ``player_username``.

    Summarizes:
    - Damped Bayesian log-odds rollup across up to ``max_games`` games.
    - Per-game screening scores & key indicators.
    - All three standout signals (Timing + Elo-Normalized Inverse-Complexity, IPR Move
      Quality z-scores, and Live Maia Human-vs-Engine Divergence) aggregated across games.
    - Top ``top_k_moves`` most anomalous post-opening moves from the highest-scoring game.
    """
    sub = user_pg_df[user_pg_df["player_username"] == username].copy()
    if sub.empty:
        return f"No games found for account '{username}'."

    if "game_id" in sub.columns:
        sub = sub.sort_values(["game_id"] + (["color"] if "color" in sub.columns else []))
    sub = sub.iloc[:max_games].reset_index(drop=True)

    acct_df = aggregate_account_scores(
        sub,
        prior_prob=prior_prob,
        score_col=score_col,
        max_games=max_games,
        damping=damping_alpha,
    )
    acct = acct_df.iloc[0]
    acct_prob = float(acct["account_prob"])
    acct_lo = float(acct["account_log_odds"])
    n_used = int(acct["n_games_used"])
    band = str(acct.get("primary_elo_band", "unknown"))
    status = "FLAGGED FOR REVIEW" if acct_prob >= account_threshold else "BELOW THRESHOLD"

    lines: list[str] = [
        "=" * 82,
        f"v2.5 ACCOUNT-LEVEL DIAGNOSTIC REPORT | {username}",
        "=" * 82,
        f"Primary Elo Band : {band} | Games analyzed: {n_used} (cap N={max_games})",
        f"Damped Rollup    : P_acct={acct_prob:.4f} (log-odds={acct_lo:+.2f}, alpha={damping_alpha:.2f}, prior={prior_prob:.4f})",
        f"Decision         : vs. threshold {account_threshold:.4f}  -->  [{status}]",
    ]
    if "true_is_bot" in acct:
        mimic_tag = " [human-mimicry BOT]" if bool(acct.get("is_human_mimic_bot", False)) else ""
        gt_str = f"BOT (1){mimic_tag}" if int(acct["true_is_bot"]) == 1 else "Human (0)"
        lines.append(f"Ground truth     : {gt_str}")

    # Transform IPR and Inverse-Complexity z-scores for the account's games.
    ipr_z = ipr_normalizer.transform(sub)
    inv_z = inv_complexity_normalizer.transform(sub) if inv_complexity_normalizer is not None else pd.DataFrame(index=sub.index)

    # Signal 1 summary.
    b_tref = timing_ref.get(band, timing_ref.get("__global__", {}))
    lines.extend(["", "Signal 1 — Timing Cadence & Elo-Normalized Inverse-Complexity (Account Mean)", "-" * 82])
    for col, label, fmt in (
        ("think_time_entropy", "Think-time entropy (bits)", ".2f"),
        ("think_time_lag1_autocorr", "Lag-1 autocorrelation", ".3f"),
        ("complexity_time_corr", "Complexity-time corr (rho)", ".3f"),
        ("frac_moves_under_1s", "Fraction < 1s", ".3f"),
    ):
        val = float(sub[col].mean()) if col in sub.columns and sub[col].notna().any() else float("nan")
        ref_v = b_tref.get(col, float("nan"))
        lines.append(f"  {label:<32}: {_fmt_num(val, fmt):>8}   (human {band} med: {_fmt_num(ref_v, fmt):>8})")
    for raw_c, z_c, label in (
        ("frac_sharp_crit_under_2s", "frac_sharp_crit_under_2s_z", "Sharp/crit <2s frac (Elo z)"),
        ("trivial_vs_crit_time_ratio", "trivial_vs_crit_time_ratio_z", "Trivial/crit time ratio (Elo z)"),
    ):
        r_val = float(sub[raw_c].mean()) if raw_c in sub.columns and sub[raw_c].notna().any() else float("nan")
        z_val = float(inv_z[z_c].mean()) if z_c in inv_z.columns and inv_z[z_c].notna().any() else float("nan")
        lines.append(f"  {label:<32}: {_fmt_num(r_val, '.3f'):>8}  z={_fmt_num(z_val, '+.2f'):>6}")

    # Signal 2 summary.
    lines.extend(["", "Signal 2 — IPR Move Quality (Account Mean vs. Train Human Elo Band)", "-" * 82])
    for raw_c, z_c, label, fmt in (
        ("cpl_mean", "cpl_mean_z", "Overall CPL mean (cp)", ".1f"),
        ("crit_cpl_mean", "crit_cpl_mean_z", "Critical CPL mean (cp)", ".1f"),
        ("crit_frac_cpl_le_10", "crit_frac_cpl_le_10_z", "Critical near-exact (<=10cp)", ".3f"),
    ):
        r_val = float(sub[raw_c].mean()) if raw_c in sub.columns and sub[raw_c].notna().any() else float("nan")
        z_val = float(ipr_z[z_c].mean()) if z_c in ipr_z.columns and ipr_z[z_c].notna().any() else float("nan")
        lines.append(f"  {label:<32}: {_fmt_num(r_val, fmt):>8}  z={_fmt_num(z_val, '+.2f'):>6}")

    # Signal 3 summary.
    lines.extend(["", "Signal 3 — Live Maia Human-vs-Engine Divergence (Top-5 Critical Moves)", "-" * 82])
    m_prob = float(sub["maia_mean_prob"].mean()) if "maia_mean_prob" in sub.columns and sub["maia_mean_prob"].notna().any() else float("nan")
    m_rate = float(sub["maia_inhuman_rate"].mean()) if "maia_inhuman_rate" in sub.columns and sub["maia_inhuman_rate"].notna().any() else float("nan")
    m_cnt = float(sub["maia_inhuman_count"].sum()) if "maia_inhuman_count" in sub.columns and sub["maia_inhuman_count"].notna().any() else 0.0
    m_tot = int(sub["n_maia_scored"].sum()) if "n_maia_scored" in sub.columns else 0
    lines.append(f"  Mean Maia human probability     : {_fmt_num(m_prob, '.3f'):>8}   (scored {m_tot} critical moves)")
    lines.append(f"  Inhuman rate (P<0.10 & CPL<=10) : {_fmt_num(m_rate, '.3f'):>8}   ({int(round(m_cnt))}/{m_tot} moves)")

    # Per-game breakdown sorted by single-game score.
    lines.extend(["", "Per-Game Screening Breakdown (sorted by single-game score)", "-" * 82])
    lines.append("  game_id    color   score   entropy  crit_cpl_z  maia_p  inhuman_r")
    sub_view = sub.copy()
    sub_view["_crit_z"] = ipr_z["crit_cpl_mean_z"].to_numpy() if "crit_cpl_mean_z" in ipr_z.columns else np.nan
    sub_sorted = sub_view.sort_values(score_col, ascending=False)
    for _, g in sub_sorted.iterrows():
        lines.append(
            f"  {str(g['game_id']):<10} {str(g.get('color', '')):<6}  "
            f"{_fmt_num(g[score_col], '.4f'):>6}  "
            f"{_fmt_num(g.get('think_time_entropy', np.nan), '.2f'):>7}  "
            f"{_fmt_num(g['_crit_z'], '+.2f'):>10}  "
            f"{_fmt_num(g.get('maia_mean_prob', np.nan), '.3f'):>6}  "
            f"{_fmt_num(g.get('maia_inhuman_rate', np.nan), '.3f'):>9}"
        )

    # Top anomalous moves from the highest-scoring game.
    top_game = sub_sorted.iloc[0]
    gid = str(top_game["game_id"])
    color = str(top_game.get("color", "white"))
    mv = moves_df[moves_df["game_id"] == gid].copy()
    if not mv.empty:
        if "cpl_cp" not in mv.columns or "prev_eval_delta_cp" not in mv.columns:
            mv = annotate_move_eval_signals(mv)
        is_w = 1 if color == "white" else 0
        mv = mv[mv["is_white"] == is_w].copy()
        top_moves = select_anomalous_moves(mv, top_k=top_k_moves)
    else:
        top_moves = pd.DataFrame()

    lines.extend(["", f"Top {top_k_moves} Anomalous Moves from Highest-Scoring Game ({gid}, {color})", "-" * 82])
    if top_moves.empty:
        lines.append("  No post-opening moves available.")
    else:
        for idx, m in top_moves.iterrows():
            ply = int(m["ply"])
            move_no = (ply + 1) // 2
            side_dot = "." if int(m["is_white"]) == 1 else "..."
            uci_str = f" {m['move_uci']}" if "move_uci" in m and isinstance(m["move_uci"], str) else ""
            crit_tag = "CRIT" if bool(m.get("is_critical", False)) else "    "
            lines.append(
                f"  #{idx + 1} ply {ply:>3} ({move_no}{side_dot}{uci_str}) [{crit_tag}] | "
                f"CPL {_fmt_num(m.get('cpl_cp', np.nan), '.0f')} cp | "
                f"t={_fmt_num(m.get('think_time_sec', np.nan), '.1f')}s | "
                f"{m['anomaly_reason']}"
            )

    lines.append("=" * 82)
    return "\n".join(lines)
