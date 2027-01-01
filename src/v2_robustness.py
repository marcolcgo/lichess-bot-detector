"""Robustness, zero-BOT-overlap splitting, source-confound auditing,
group-aware XGBoost tuning, sigmoid calibration, and artifact export helpers
for the v2 two-signal IPR-inspired player-game detector.

Design guarantees:
- Strictly zero overlapping ``game_id``s AND zero overlapping BOT usernames
  across train / val / test (both at move level and player-game level).
- Preserves ``eval_subset.parquet`` exclusions: zero format metadata
  (``base_sec``, ``inc_sec``, ``time_control_cat``) and zero ``%eval`` imputation.
- All tuning and Platt sigmoid calibration run strictly inside ``train`` using
  ``StratifiedGroupKFold(groups=player_username)`` so ``val`` remains a clean
  out-of-sample calibration/threshold split and ``test`` is touched only once.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
import xgboost as xgb

from src.v2_features import (
    COMBINED_FEATURES,
    ELO_BAND_ORDER,
    FORMAT_METADATA_COLS,
    IPR_Z_FEATURES,
    RAW_CPL_FEATURES,
    TIMING_FEATURES,
    EloBandIPRNormalizer,
    build_v2_preprocessor,
    fit_human_timing_reference,
    gain_importance_table,
)

REQUIRED_ARTIFACT_KEYS: tuple[str, ...] = (
    "artifact_version",
    "calibrated_model",
    "ipr_normalizer",
    "elo_band_baseline_stats",
    "elo_band_global_stats",
    "timing_reference",
    "feature_names",
    "timing_features",
    "raw_cpl_features",
    "ipr_z_features",
    "threshold",
    "best_params",
    "metadata",
)


def _stratified_split_ids(
    meta_df: pd.DataFrame,
    target_col: str,
    test_size: float,
    random_state: int,
) -> tuple[list[str], list[str]]:
    """Split ``meta_df['game_id']`` into (left, right), gracefully falling back if strata are tiny."""
    ids = meta_df["game_id"].to_numpy()
    if len(ids) < 2:
        return ids.tolist(), []

    strat_vals = meta_df[target_col].astype(str)
    counts = strat_vals.value_counts()
    n_test = max(1, int(round(len(ids) * test_size)))
    n_classes = len(counts)

    if (counts >= 2).all() and n_test >= n_classes and (len(ids) - n_test) >= n_classes:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        left_idx, right_idx = next(splitter.split(ids, strat_vals))
        return ids[left_idx].tolist(), ids[right_idx].tolist()

    # Fallback: deterministic shuffled split when a tiny synthetic dataset lacks >=2 per stratum.
    rng = np.random.default_rng(random_state)
    perm = rng.permutation(len(ids))
    cut = max(1, len(ids) - n_test)
    return ids[perm[:cut]].tolist(), ids[perm[cut:]].tolist()


def split_zero_bot_overlap(
    moves_df: pd.DataFrame,
    test_size: float = 0.20,
    val_size: float = 0.20,
    hub_min_pg: int = 4,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split move rows into train / val / test with ZERO BOT username and ZERO game_id overlap.

    Why a hub-clustered BOT partition?
    In ``eval_subset.parquet``, most BOT games are BOT-vs-BOT matches linked into a
    single large star-chained component. Grouping by full connected components would
    dump ~81% of BOT games into one split, while random BOT-username partitioning
    would drop ~43% as cross-split bridge games. Instead, we:
      1. Build the weighted BOT-vs-BOT adjacency graph across *all* plies.
      2. Assign hub BOTs (``>= hub_min_pg`` player-games) to balance Elo-band quotas
         while preferring splits containing their graph neighbors.
      3. Assign non-hub BOTs to the split of their strongest assigned neighbor to
         minimize cross-split bridge games.
      4. Drop any remaining cross-split BOT-vs-BOT bridge games so zero BOT username
         and zero ``game_id`` ever appear in multiple splits.
      5. Split human-only games via ``StratifiedShuffleSplit`` on ``(elo_band, source)``.
    """
    if not (0 < test_size < 1) or not (0 < val_size < 1) or (test_size + val_size >= 1):
        raise ValueError("test_size and val_size must be in (0, 1) and sum to < 1.")

    required_cols = {"game_id", "is_white", "is_bot", "player_username"}
    missing = required_cols - set(moves_df.columns)
    if missing:
        raise ValueError(f"moves_df is missing required columns: {sorted(missing)}")

    work = moves_df.copy()
    if "elo_band" not in work.columns:
        work["elo_band"] = "unknown"
    if "source" not in work.columns:
        work["source"] = "unknown"

    # Build player-game summary across ALL plies so zero-overlap holds at both move and pg level.
    pg = (
        work.groupby(["game_id", "is_white"], as_index=False)
        .agg(
            is_bot=("is_bot", "max"),
            player_username=("player_username", "first"),
            elo_band=("elo_band", "first"),
            source=("source", "first"),
        )
    )

    bot_pg = pg[pg["is_bot"] == 1].copy()
    bot_game_ids = set(bot_pg["game_id"].unique())
    all_game_ids = set(pg["game_id"].unique())
    human_only_ids = sorted(all_game_ids - bot_game_ids)

    targets = {
        "train": 1.0 - val_size - test_size,
        "val": val_size,
        "test": test_size,
    }
    split_order = ("train", "val", "test")

    kept_bot_games: dict[str, set[str]] = {s: set() for s in split_order}
    dropped_bridge_games: list[str] = []
    bot_split_map: dict[str, str] = {}

    if not bot_pg.empty:
        g_to_bots = bot_pg.groupby("game_id")["player_username"].apply(list)

        # Build weighted BOT-vs-BOT adjacency graph (edge weight = shared games).
        adj: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for bots in g_to_bots:
            if len(bots) == 2 and bots[0] != bots[1]:
                a, b = bots[0], bots[1]
                adj[a][b] += 1
                adj[b][a] += 1

        bot_counts = bot_pg.groupby("player_username").size().to_dict()
        bot_band = (
            bot_pg.groupby("player_username")["elo_band"]
            .agg(lambda s: str(s.mode().iloc[0]))
            .to_dict()
        )
        band_totals = bot_pg.groupby("elo_band").size().to_dict()
        band_load: dict[str, dict[str, int]] = {
            str(b): {s: 0 for s in split_order} for b in band_totals
        }
        split_load: dict[str, int] = {s: 0 for s in split_order}
        total_bot_pg = len(bot_pg)

        # Seed deterministic tie-breaking with random_state while preserving descending hub order.
        rng = np.random.default_rng(random_state)
        unique_bots = sorted(bot_counts.keys())
        jitter = {u: float(rng.random()) for u in unique_bots}

        hubs = sorted(
            [u for u, c in bot_counts.items() if c >= hub_min_pg],
            key=lambda u: (-bot_counts[u], -sum(adj[u].values()), jitter[u]),
        )
        non_hubs = sorted(
            [u for u, c in bot_counts.items() if c < hub_min_pg],
            key=lambda u: (-bot_counts[u], -sum(adj[u].values()), jitter[u]),
        )

        # Pass 1: assign hubs balancing per-Elo-band quotas with graph affinity.
        for u in hubs:
            b = bot_band[u]
            best_s = max(
                split_order,
                key=lambda s: (
                    2.0 * (band_totals[b] * targets[s] - band_load[b][s]) / max(1.0, band_totals[b] * targets[s])
                    + 1.0 * (total_bot_pg * targets[s] - split_load[s]) / max(1.0, total_bot_pg * targets[s])
                    + 0.25 * sum(w for nb, w in adj[u].items() if bot_split_map.get(nb) == s),
                    -split_load[s],
                ),
            )
            bot_split_map[u] = best_s
            band_load[b][best_s] += bot_counts[u]
            split_load[best_s] += bot_counts[u]

        # Pass 2: attach non-hub BOTs to the split of their strongest assigned neighbor.
        for u in non_hubs:
            b = bot_band[u]
            aff_by_s = {
                s: sum(w for nb, w in adj[u].items() if bot_split_map.get(nb) == s)
                for s in split_order
            }
            if max(aff_by_s.values()) > 0:
                best_s = max(
                    split_order,
                    key=lambda s: (
                        aff_by_s[s],
                        band_totals[b] * targets[s] - band_load[b][s],
                    ),
                )
            else:
                best_s = max(
                    split_order,
                    key=lambda s: (band_totals[b] * targets[s] - band_load[b][s])
                    / max(1.0, band_totals[b] * targets[s]),
                )
            bot_split_map[u] = best_s
            band_load[b][best_s] += bot_counts[u]
            split_load[best_s] += bot_counts[u]

        # Keep BOT games whose BOT participant(s) all land in the same split; drop cross-split bridges.
        for gid, bots in g_to_bots.items():
            splits_for_game = {bot_split_map[b] for b in bots}
            if len(splits_for_game) == 1:
                kept_bot_games[next(iter(splits_for_game))].add(str(gid))
            else:
                dropped_bridge_games.append(str(gid))

    # Split human-only games stratified by (elo_band, source) to preserve Elo/source balance.
    hum_games: dict[str, set[str]] = {s: set() for s in split_order}
    if human_only_ids:
        hum_meta = (
            pg[pg["game_id"].isin(human_only_ids)]
            .groupby("game_id", as_index=False)
            .agg(
                elo_band=("elo_band", "first"),
                source=("source", "first"),
            )
        )
        hum_meta["strat_key"] = hum_meta["elo_band"].astype(str) + "|" + hum_meta["source"].astype(str)
        # Fall back to elo_band only if any (elo_band, source) stratum has < 2 games.
        if (hum_meta["strat_key"].value_counts() < 2).any():
            strat_col = "elo_band"
        else:
            strat_col = "strat_key"

        train_val_ids, test_h_ids = _stratified_split_ids(
            hum_meta, strat_col, test_size=test_size, random_state=random_state
        )
        rel_val = val_size / (1.0 - test_size)
        tv_meta = hum_meta[hum_meta["game_id"].isin(train_val_ids)].reset_index(drop=True)
        train_h_ids, val_h_ids = _stratified_split_ids(
            tv_meta, strat_col, test_size=rel_val, random_state=random_state
        )
        hum_games["train"] = set(train_h_ids)
        hum_games["val"] = set(val_h_ids)
        hum_games["test"] = set(test_h_ids)

    split_dfs: dict[str, pd.DataFrame] = {}
    for s in split_order:
        keep_ids = kept_bot_games[s] | hum_games[s]
        part = work[work["game_id"].isin(keep_ids)].copy()
        part["split"] = s
        split_dfs[s] = part.reset_index(drop=True)

    train_df, val_df, test_df = split_dfs["train"], split_dfs["val"], split_dfs["test"]

    # Hard leakage assertions: zero game_id overlap AND zero BOT username overlap across all pairs.
    for a_name, a_df, b_name, b_df in (
        ("train", train_df, "val", val_df),
        ("train", train_df, "test", test_df),
        ("val", val_df, "test", test_df),
    ):
        gid_ov = set(a_df["game_id"]) & set(b_df["game_id"])
        assert not gid_ov, f"game_id leakage between {a_name} and {b_name}: {len(gid_ov)}"
        a_bots = set(a_df.loc[a_df["is_bot"] == 1, "player_username"])
        b_bots = set(b_df.loc[b_df["is_bot"] == 1, "player_username"])
        bot_ov = a_bots & b_bots
        assert not bot_ov, f"BOT username leakage between {a_name} and {b_name}: {len(bot_ov)}"

    split_meta: dict[str, Any] = {
        "n_games_total": int(len(all_game_ids)),
        "n_bot_games_total": int(len(bot_game_ids)),
        "n_bot_games_kept": int(sum(len(v) for v in kept_bot_games.values())),
        "n_bridge_games_dropped": int(len(dropped_bridge_games)),
        "bridge_game_ids": sorted(dropped_bridge_games),
        "hub_min_pg": int(hub_min_pg),
    }
    return train_df, val_df, test_df, split_meta


def build_split_verification_table(
    train_pg_df: pd.DataFrame,
    val_pg_df: pd.DataFrame,
    test_pg_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return pairwise overlap audit and per-(split, elo_band) balance tables."""
    splits = (("train", train_pg_df), ("val", val_pg_df), ("test", test_pg_df))

    overlap_rows: list[dict[str, Any]] = []
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            n1, df1 = splits[i]
            n2, df2 = splits[j]
            gid_ov = len(set(df1["game_id"]) & set(df2["game_id"]))
            bot_ov = len(
                set(df1.loc[df1["is_bot"] == 1, "player_username"])
                & set(df2.loc[df2["is_bot"] == 1, "player_username"])
            )
            hum_ov = len(
                set(df1.loc[df1["is_bot"] == 0, "player_username"])
                & set(df2.loc[df2["is_bot"] == 0, "player_username"])
            )
            overlap_rows.append(
                {
                    "pair": f"{n1} vs {n2}",
                    "game_id_overlap": gid_ov,
                    "bot_username_overlap": bot_ov,
                    "human_username_overlap": hum_ov,
                }
            )
    overlap_df = pd.DataFrame(overlap_rows)

    combined = pd.concat(
        [df.assign(split=name) for name, df in splits],
        ignore_index=True,
    )
    balance_rows: list[dict[str, Any]] = []
    for name, df in splits:
        for band in ELO_BAND_ORDER:
            sub = df[df["elo_band"].astype(str) == band]
            if sub.empty:
                continue
            n_tot = len(sub)
            n_bot = int((sub["is_bot"] == 1).sum())
            n_hum = n_tot - n_bot
            uniq_bot = int(sub.loc[sub["is_bot"] == 1, "player_username"].nunique())
            api_share = float((sub["source"] == "lichess_api").mean()) if "source" in sub.columns else float("nan")
            balance_rows.append(
                {
                    "split": name,
                    "elo_band": band,
                    "total_pg": n_tot,
                    "bots": n_bot,
                    "humans": n_hum,
                    "bot_rate": round(n_bot / n_tot, 4),
                    "uniq_bot_users": uniq_bot,
                    "lichess_api_share": round(api_share, 4),
                }
            )
    balance_df = pd.DataFrame(balance_rows)
    return overlap_df, balance_df


def _fit_source_probe(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    label: str,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit a 25-feature source classifier (``lichess_api`` vs. ``local_pgn_zst``) to audit confound."""
    y_tr = (train_df["source"] == "lichess_api").astype(int).to_numpy()
    y_va = (val_df["source"] == "lichess_api").astype(int).to_numpy()
    n_pos = int((y_tr == 1).sum())
    n_neg = int((y_tr == 0).sum())

    if n_pos == 0 or n_neg == 0 or len(np.unique(y_va)) < 2:
        return {
            "label": label,
            "roc_auc": float("nan"),
            "pr_auc": float("nan"),
            "dummy_pr_auc": float(y_va.mean()),
            "base_rate": float(y_va.mean()),
            "lift": float("nan"),
            "gain_df": pd.DataFrame(columns=["feature", "gain", "gain_share_pct"]),
            "val_prob": np.full(len(val_df), float("nan")),
        }

    # Dummy baseline predicts majority class.
    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y_tr), 1)), y_tr)
    dummy_prob = dummy.predict_proba(np.zeros((len(y_va), 1)))[:, 1]
    dummy_pr_auc = float(average_precision_score(y_va, dummy_prob))

    prep = build_v2_preprocessor("combined")
    # Pass train_df["is_bot"] if both classes exist so human-only IPR baseline is well-defined.
    y_ipr = train_df["is_bot"].to_numpy() if train_df["is_bot"].nunique() == 2 else np.zeros(len(train_df), dtype=int)
    X_tr_t = prep.fit_transform(train_df, y_ipr)
    X_va_t = prep.transform(val_df)

    clf = xgb.XGBClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=n_neg / n_pos,
        tree_method="hist",
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )
    clf.fit(X_tr_t, y_tr, verbose=False)
    val_prob = clf.predict_proba(X_va_t)[:, 1]
    pr_auc = float(average_precision_score(y_va, val_prob))
    roc_auc = float(roc_auc_score(y_va, val_prob))
    base_rate = float(y_va.mean())
    gain_df = gain_importance_table(clf, list(X_tr_t.columns), top_n=10)

    return {
        "label": label,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "dummy_pr_auc": dummy_pr_auc,
        "base_rate": base_rate,
        "lift": pr_auc / base_rate if base_rate > 0 else float("nan"),
        "gain_df": gain_df,
        "val_prob": val_prob,
    }


def run_source_confound_audit(
    train_pg_df: pd.DataFrame,
    val_pg_df: pd.DataFrame,
    val_prob: np.ndarray,
    threshold: float = 0.50,
    random_state: int = 42,
) -> dict[str, Any]:
    """Audit ``local_pgn_zst`` vs. ``lichess_api`` slice behavior and source separability.

    Runs two source-classifier probes using the exact 25 v2 features:
    - Probe A (all player-games): measures combined source + BOT-prevalence separability.
    - Probe B (humans only): isolates pure source confound without class-label confound,
      plus within-Elo-band human source ROC-AUC.
    """
    probs = np.asarray(val_prob, dtype=float)
    preds = (probs >= threshold).astype(int)

    # 1) Detector performance sliced by source on val_pg_df.
    slice_rows: list[dict[str, Any]] = []
    for src in ("local_pgn_zst", "lichess_api"):
        mask = (val_pg_df["source"] == src).to_numpy()
        if not mask.any():
            continue
        yt = val_pg_df.loc[mask, "is_bot"].to_numpy(dtype=int)
        yp = preds[mask]
        pr = probs[mask]
        n_hum = int((yt == 0).sum())
        n_bot = int((yt == 1).sum())
        fp = int(((yp == 1) & (yt == 0)).sum())
        slice_rows.append(
            {
                "source": src,
                "rows": int(mask.sum()),
                "true_bot": n_bot,
                "true_human": n_hum,
                "bot_rate": round(float(yt.mean()), 4),
                "pr_auc": round(float(average_precision_score(yt, pr)), 4) if (n_bot > 0 and n_hum > 0) else float("nan"),
                "human_fp": fp,
                "human_fpr": round(fp / n_hum, 4) if n_hum > 0 else float("nan"),
                "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
                "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
                "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
                "mean_human_prob": round(float(pr[yt == 0].mean()), 4) if n_hum > 0 else float("nan"),
                "mean_bot_prob": round(float(pr[yt == 1].mean()), 4) if n_bot > 0 else float("nan"),
            }
        )
    source_slices_df = pd.DataFrame(slice_rows)

    # 2) Human-only detector score comparison by (elo_band, source) on val_pg_df.
    hum_val_rows: list[dict[str, Any]] = []
    for band in ELO_BAND_ORDER:
        for src in ("local_pgn_zst", "lichess_api"):
            mask = (
                (val_pg_df["is_bot"] == 0)
                & (val_pg_df["elo_band"].astype(str) == band)
                & (val_pg_df["source"] == src)
            ).to_numpy()
            if not mask.any():
                continue
            fp = int((preds[mask] == 1).sum())
            hum_val_rows.append(
                {
                    "elo_band": band,
                    "source": src,
                    "n_human": int(mask.sum()),
                    "mean_bot_prob": round(float(probs[mask].mean()), 4),
                    "human_fp": fp,
                    "human_fpr": round(fp / int(mask.sum()), 4),
                }
            )
    human_elo_source_df = pd.DataFrame(hum_val_rows)

    # 3) Source-classifier confound probes (Probe A: all rows, Probe B: humans only).
    probe_all = _fit_source_probe(train_pg_df, val_pg_df, "Probe A: All player-games", random_state=random_state)
    tr_hum = train_pg_df[train_pg_df["is_bot"] == 0].reset_index(drop=True)
    va_hum = val_pg_df[val_pg_df["is_bot"] == 0].reset_index(drop=True)
    probe_humans = _fit_source_probe(tr_hum, va_hum, "Probe B: Humans only", random_state=random_state)

    # Per-Elo-band human-only source ROC-AUC using Probe B probabilities.
    probe_band_rows: list[dict[str, Any]] = []
    if np.isfinite(probe_humans["val_prob"]).all():
        y_va_src = (va_hum["source"] == "lichess_api").astype(int).to_numpy()
        for band in ELO_BAND_ORDER:
            bmask = (va_hum["elo_band"].astype(str) == band).to_numpy()
            if not bmask.any():
                continue
            yb = y_va_src[bmask]
            n_api = int((yb == 1).sum())
            n_loc = int((yb == 0).sum())
            roc = float(roc_auc_score(yb, probe_humans["val_prob"][bmask])) if (n_api > 0 and n_loc > 0) else float("nan")
            probe_band_rows.append(
                {
                    "elo_band": band,
                    "n_local": n_loc,
                    "n_api": n_api,
                    "human_src_roc_auc": round(roc, 4) if np.isfinite(roc) else float("nan"),
                }
            )
    probe_humans_by_elo_df = pd.DataFrame(probe_band_rows)

    return {
        "source_slices_df": source_slices_df,
        "human_elo_source_df": human_elo_source_df,
        "probe_all": probe_all,
        "probe_humans": probe_humans,
        "probe_humans_by_elo_df": probe_humans_by_elo_df,
    }


def get_default_xgb_tuning_grid() -> list[dict[str, Any]]:
    """Return 18 curated XGBoost hyperparameter configs (index 0 = notebook 07 baseline)."""
    return [
        # 0: Baseline matching 07_v2_ipr_features.ipynb defaults
        {"max_depth": 4, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8, "learning_rate": 0.05, "reg_lambda": 1.0, "n_estimators": 280},
        # Shallow & strongly regularized (often generalizes best to unseen BOT usernames)
        {"max_depth": 3, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8, "learning_rate": 0.05, "reg_lambda": 1.0, "n_estimators": 300},
        {"max_depth": 3, "min_child_weight": 10, "subsample": 0.8, "colsample_bytree": 0.6, "learning_rate": 0.05, "reg_lambda": 3.0, "n_estimators": 300},
        {"max_depth": 3, "min_child_weight": 15, "subsample": 0.7, "colsample_bytree": 0.6, "learning_rate": 0.03, "reg_lambda": 10.0, "n_estimators": 400},
        {"max_depth": 3, "min_child_weight": 3, "subsample": 0.9, "colsample_bytree": 0.8, "learning_rate": 0.05, "reg_lambda": 3.0, "n_estimators": 300},
        {"max_depth": 3, "min_child_weight": 8, "subsample": 0.8, "colsample_bytree": 0.8, "learning_rate": 0.03, "reg_lambda": 3.0, "n_estimators": 400},
        # Depth 4 variations
        {"max_depth": 4, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.6, "learning_rate": 0.03, "reg_lambda": 3.0, "n_estimators": 400},
        {"max_depth": 4, "min_child_weight": 10, "subsample": 0.8, "colsample_bytree": 0.8, "learning_rate": 0.05, "reg_lambda": 3.0, "n_estimators": 300},
        {"max_depth": 4, "min_child_weight": 10, "subsample": 0.7, "colsample_bytree": 0.6, "learning_rate": 0.03, "reg_lambda": 10.0, "n_estimators": 400},
        {"max_depth": 4, "min_child_weight": 15, "subsample": 0.9, "colsample_bytree": 0.8, "learning_rate": 0.05, "reg_lambda": 10.0, "n_estimators": 300},
        {"max_depth": 4, "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8, "learning_rate": 0.03, "reg_lambda": 3.0, "n_estimators": 300},
        {"max_depth": 4, "min_child_weight": 5, "subsample": 0.9, "colsample_bytree": 1.0, "learning_rate": 0.05, "reg_lambda": 3.0, "n_estimators": 200},
        # Depth 5 variations
        {"max_depth": 5, "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8, "learning_rate": 0.03, "reg_lambda": 3.0, "n_estimators": 300},
        {"max_depth": 5, "min_child_weight": 10, "subsample": 0.7, "colsample_bytree": 0.6, "learning_rate": 0.05, "reg_lambda": 10.0, "n_estimators": 300},
        {"max_depth": 5, "min_child_weight": 15, "subsample": 0.8, "colsample_bytree": 0.8, "learning_rate": 0.03, "reg_lambda": 10.0, "n_estimators": 400},
        {"max_depth": 5, "min_child_weight": 5, "subsample": 0.9, "colsample_bytree": 0.6, "learning_rate": 0.08, "reg_lambda": 3.0, "n_estimators": 200},
        # Depth 6 regularized check
        {"max_depth": 6, "min_child_weight": 10, "subsample": 0.8, "colsample_bytree": 0.6, "learning_rate": 0.03, "reg_lambda": 10.0, "n_estimators": 300},
        {"max_depth": 6, "min_child_weight": 15, "subsample": 0.7, "colsample_bytree": 0.6, "learning_rate": 0.05, "reg_lambda": 10.0, "n_estimators": 200},
    ]


def compute_recall_at_max_fpr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_fpr: float = 0.01,
) -> tuple[float, float]:
    """Return ``(best_recall, threshold)`` subject to human FPR ``<= max_fpr``."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    n_neg = int((yt == 0).sum())
    n_pos = int((yt == 1).sum())
    if n_neg == 0 or n_pos == 0:
        return 0.0, 1.0

    max_fp = int(np.floor(max_fpr * n_neg))
    order = np.argsort(-yp, kind="mergesort")
    yt_sorted = yt[order]
    yp_sorted = yp[order]

    cum_fp = np.cumsum(yt_sorted == 0)
    cum_tp = np.cumsum(yt_sorted == 1)

    feasible = np.where(cum_fp <= max_fp)[0]
    if len(feasible) == 0:
        return 0.0, float(yp_sorted[0] + 1e-9)

    best_idx = int(feasible[-1])
    best_recall = float(cum_tp[best_idx] / n_pos)
    best_thr = float(yp_sorted[best_idx])
    return best_recall, best_thr


def tune_xgb_group_cv(
    train_pg_df: pd.DataFrame,
    param_candidates: list[dict[str, Any]] | None = None,
    n_splits: int = 5,
    target_fpr: float = 0.01,
    random_state: int = 42,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Tune combined two-signal XGBoost using ``StratifiedGroupKFold`` grouped by username.

    Each fold fits its own ``EloBandIPRNormalizer`` (human-only) and ``scale_pos_weight``
    strictly inside the fold's training indices to guarantee zero cross-fold leakage.
    """
    candidates = param_candidates if param_candidates is not None else get_default_xgb_tuning_grid()
    y_train = train_pg_df["is_bot"].to_numpy(dtype=int)
    groups = train_pg_df["player_username"].to_numpy()
    mask_2500 = (train_pg_df["elo_band"].astype(str) == "2500+").to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_splits = list(sgkf.split(train_pg_df, y_train, groups=groups))

    rows: list[dict[str, Any]] = []
    for idx, params in enumerate(candidates):
        oof_prob = np.zeros(len(train_pg_df), dtype=float)
        fold_pr_aucs: list[float] = []

        for tr_idx, va_idx in cv_splits:
            tr_fold = train_pg_df.iloc[tr_idx]
            va_fold = train_pg_df.iloc[va_idx]
            y_tr_f = y_train[tr_idx]
            y_va_f = y_train[va_idx]
            n_pos = int((y_tr_f == 1).sum())
            n_neg = int((y_tr_f == 0).sum())

            pipe = Pipeline(
                [
                    ("preprocess", build_v2_preprocessor("combined")),
                    (
                        "clf",
                        xgb.XGBClassifier(
                            **params,
                            scale_pos_weight=n_neg / max(1, n_pos),
                            tree_method="hist",
                            eval_metric="aucpr",
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                    ),
                ]
            )
            pipe.fit(tr_fold, y_tr_f)
            preds = pipe.predict_proba(va_fold)[:, 1]
            oof_prob[va_idx] = preds
            if len(np.unique(y_va_f)) == 2:
                fold_pr_aucs.append(float(average_precision_score(y_va_f, preds)))

        oof_pr_auc = float(average_precision_score(y_train, oof_prob))
        rec_1pct, thr_1pct = compute_recall_at_max_fpr(y_train, oof_prob, max_fpr=target_fpr)
        rec_2500, _ = compute_recall_at_max_fpr(
            y_train[mask_2500], oof_prob[mask_2500], max_fpr=target_fpr
        ) if mask_2500.any() else (float("nan"), float("nan"))

        # Weighted objective balancing ranking quality (PR-AUC) and ultra-low-FPR sensitivity.
        sel_score = 0.60 * oof_pr_auc + 0.40 * rec_1pct
        rows.append(
            {
                "cand_id": idx,
                **params,
                "oof_pr_auc": round(oof_pr_auc, 4),
                "mean_fold_pr_auc": round(float(np.mean(fold_pr_aucs)), 4) if fold_pr_aucs else float("nan"),
                "std_fold_pr_auc": round(float(np.std(fold_pr_aucs)), 4) if fold_pr_aucs else float("nan"),
                "oof_rec@1%fpr": round(rec_1pct, 4),
                "oof_2500_rec@1%fpr": round(rec_2500, 4),
                "oof_thr@1%fpr": round(thr_1pct, 4),
                "selection_score": round(sel_score, 4),
            }
        )

    results_df = pd.DataFrame(rows).sort_values("selection_score", ascending=False).reset_index(drop=True)
    best_cand_id = int(results_df.iloc[0]["cand_id"])
    best_params = dict(candidates[best_cand_id])
    return best_params, results_df


def fit_uncalibrated_and_calibrated_v2(
    train_pg_df: pd.DataFrame,
    best_params: dict[str, Any],
    n_splits: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit uncalibrated Pipeline and sigmoid-calibrated model strictly on ``train_pg_df``.

    Uses ``CalibratedClassifierCV(method='sigmoid', cv=StratifiedGroupKFold(...), ensemble=False)``
    so Platt scaling is fit strictly on username-grouped out-of-fold predictions from ``train``,
    leaving ``val`` 100% out-of-sample for calibration checking and threshold tuning, and ``test``
    completely untouched.
    """
    y_train = train_pg_df["is_bot"].to_numpy(dtype=int)
    groups = train_pg_df["player_username"].to_numpy()
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = n_neg / max(1, n_pos)

    base_pipeline = Pipeline(
        [
            ("preprocess", build_v2_preprocessor("combined")),
            (
                "clf",
                xgb.XGBClassifier(
                    **best_params,
                    scale_pos_weight=scale_pos_weight,
                    tree_method="hist",
                    eval_metric="aucpr",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    uncalibrated_pipeline = clone(base_pipeline)
    uncalibrated_pipeline.fit(train_pg_df, y_train)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_splits = list(sgkf.split(train_pg_df, y_train, groups=groups))

    # ensemble=False refits one final Pipeline on all of train_pg_df and calibrates it with
    # Platt sigmoid fitted strictly on the out-of-fold train predictions (monotonic -> keeps PR-AUC!).
    calibrated_model = CalibratedClassifierCV(
        estimator=clone(base_pipeline),
        method="sigmoid",
        cv=cv_splits,
        ensemble=False,
    )
    calibrated_model.fit(train_pg_df, y_train)

    fitted_pipeline = calibrated_model.calibrated_classifiers_[0].estimator
    ipr_normalizer = fitted_pipeline.named_steps["preprocess"].named_transformers_["ipr"]
    timing_ref = fit_human_timing_reference(train_pg_df)

    return {
        "uncalibrated_pipeline": uncalibrated_pipeline,
        "calibrated_model": calibrated_model,
        "fitted_pipeline": fitted_pipeline,
        "ipr_normalizer": ipr_normalizer,
        "timing_ref": timing_ref,
        "scale_pos_weight": float(scale_pos_weight),
        "best_params": dict(best_params),
    }


def save_v2_detector_artifact(
    output_path: Path | str,
    calibrated_model: Any,
    ipr_normalizer: EloBandIPRNormalizer,
    timing_ref: dict[str, dict[str, float]],
    threshold: float,
    best_params: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Export the calibrated v2 detector bundle via joblib for downstream CLI/UI use."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Guardrail: verify zero format metadata sneaks into exported feature lists.
    leaked = set(FORMAT_METADATA_COLS) & set(COMBINED_FEATURES)
    if leaked:
        raise ValueError(f"Format metadata found in COMBINED_FEATURES: {leaked}")

    bundle = {
        "artifact_version": "v2.1",
        "calibrated_model": calibrated_model,
        "ipr_normalizer": ipr_normalizer,
        "elo_band_baseline_stats": ipr_normalizer.band_stats_,
        "elo_band_global_stats": ipr_normalizer.global_stats_,
        "timing_reference": timing_ref,
        "feature_names": list(COMBINED_FEATURES),
        "timing_features": list(TIMING_FEATURES),
        "raw_cpl_features": list(RAW_CPL_FEATURES),
        "ipr_z_features": list(IPR_Z_FEATURES),
        "threshold": float(threshold),
        "best_params": dict(best_params),
        "metadata": dict(metadata) if metadata is not None else {},
    }
    joblib.dump(bundle, out)
    return out


def load_v2_detector_artifact(path: Path | str) -> dict[str, Any]:
    """Load and validate an exported v2 detector joblib bundle."""
    bundle = joblib.load(Path(path))
    if not isinstance(bundle, dict):
        raise TypeError("Expected exported artifact to be a dict bundle.")
    missing = [k for k in REQUIRED_ARTIFACT_KEYS if k not in bundle]
    if missing:
        raise ValueError(f"Exported artifact is missing required keys: {missing}")
    return bundle


def score_player_games(
    artifact: dict[str, Any],
    pg_df: pd.DataFrame,
) -> pd.DataFrame:
    """Score player-game rows using an exported v2 detector artifact."""
    probs = artifact["calibrated_model"].predict_proba(pg_df)[:, 1]
    thr = float(artifact["threshold"])

    id_cols = [c for c in ("game_id", "color", "player_username", "elo_band", "is_bot") if c in pg_df.columns]
    out = pg_df[id_cols].copy().reset_index(drop=True)
    out["bot_score"] = probs
    out["threshold"] = thr
    out["is_flagged"] = probs >= thr
    return out
