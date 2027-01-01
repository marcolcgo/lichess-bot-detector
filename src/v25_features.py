"""v2.5 signature feature engineering (Inverse-Complexity Timing + Top-5 Critical
Maia Human-vs-Engine Divergence), group-CV tuning, sigmoid calibration, and
artifact export built cleanly on top of v2 (`src/v2_features.py`, `src/v2_robustness.py`).

Design guarantees:
- Leaves v2 modules and `models/v2_ipr_detector.joblib` completely untouched.
- Strictly excludes game-format metadata (`base_sec`, `inc_sec`, `time_control_cat`).
- Zero imputation of missing `%eval`, critical-timing, or Maia divergence values.
- Source-missingness leakage guard: if `move_uci`/`fen_before` is absent or present
  asymmetrically across data sources (e.g., local PGN vs. Lichess API), Maia
  features are emitted uniformly as `NaN` rather than leaking source identity.
- All Elo-band IPR baselines, hyperparameters, calibration, and class prior are
  fitted strictly inside the zero-BOT-overlap `train` split.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import chess
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
import xgboost as xgb

from src.fetch_eval_games import tag_human_mimic_bots
from src.v2_features import (
    ELO_BAND_ORDER,
    FORMAT_METADATA_COLS,
    IPR_Z_FEATURES,
    RAW_CPL_FEATURES,
    TIMING_FEATURES,
    EloBandIPRNormalizer,
    _fmt_num,
    aggregate_v2_player_games,
    annotate_move_eval_signals,
    fit_human_timing_reference,
    select_anomalous_moves,
)
from src.v2_robustness import compute_recall_at_max_fpr, get_default_xgb_tuning_grid

REPO_ROOT = Path(__file__).resolve().parent.parent

# Signature Feature 1: Inverse-Complexity Timing (raw columns computed after ply > 10,
# then converted into train-only Elo-band human z-scores inside ColumnTransformer so fast
# 2500+ blitz humans are compared against 2500+ humans rather than penalized globally).
INVERSE_COMPLEXITY_TIMING_FEATURES: tuple[str, ...] = (
    "frac_sharp_crit_under_2s",
    "trivial_vs_crit_time_ratio",
)
INVERSE_COMPLEXITY_Z_FEATURES: tuple[str, ...] = (
    "frac_sharp_crit_under_2s_z",
    "trivial_vs_crit_time_ratio_z",
)

# Signature Feature 2: Maia Human-vs-Engine Divergence (top-5 highest-leverage critical moves).
MAIA_DIVERGENCE_FEATURES: tuple[str, ...] = (
    "maia_mean_prob",
    "maia_inhuman_count",
    "maia_inhuman_rate",
)

# Full v2.5 feature sets (30 total: 13 v2 timing + 2 Elo-normalized inv-complexity z + 12 IPR z + 3 Maia).
V25_TIMING_FEATURES: tuple[str, ...] = TIMING_FEATURES + INVERSE_COMPLEXITY_Z_FEATURES
V25_COMBINED_FEATURES: tuple[str, ...] = (
    V25_TIMING_FEATURES + IPR_Z_FEATURES + MAIA_DIVERGENCE_FEATURES
)

# Band-matched Maia weights (CSSLab Maia models trained on human games per Elo band).
MAIA_ELO_BAND_TO_MODEL: dict[str, str] = {
    "<1500": "maia-1300",
    "1500-2000": "maia-1700",
    "2000-2500": "maia-1900",
    "2500+": "maia-1900",
    "unknown": "maia-1500",
}

REQUIRED_V25_ARTIFACT_KEYS: tuple[str, ...] = (
    "artifact_version",
    "calibrated_model",
    "ipr_normalizer",
    "inv_complexity_normalizer",
    "elo_band_baseline_stats",
    "elo_band_global_stats",
    "inv_complexity_baseline_stats",
    "inv_complexity_global_stats",
    "timing_reference",
    "maia_config",
    "feature_names",
    "timing_features",
    "inverse_complexity_features",
    "inverse_complexity_z_features",
    "raw_cpl_features",
    "ipr_z_features",
    "maia_features",
    "prior_bot_rate",
    "damping_alpha",
    "single_game_threshold",
    "account_rollup_thresholds",
    "threshold",
    "best_params",
    "metadata",
)


# ---------------------------------------------------------------------------
# Signature Feature 1: Inverse-Complexity Timing
# ---------------------------------------------------------------------------


def annotate_inverse_complexity_flags(
    post_moves_df: pd.DataFrame,
    sharp_swing_cp: float = 50.0,
    trivial_swing_cp: float = 15.0,
) -> pd.DataFrame:
    """Flag each post-opening move as sharp/critical or trivial/forced (mutually exclusive).

    - ``is_sharp_critical``: balanced/sharp position (``|prev_eval| <= 300 cp``)
      right after an opponent move creating ``>= sharp_swing_cp`` eval swing.
    - ``is_trivial_forced``: decided position (``|prev_eval| > 300 cp``) OR a
      quiet/tiny-swing position (``prev_eval_delta_cp <= trivial_swing_cp``).

    Missing evals stay excluded from both flags so we never impute complexity.
    """
    out = post_moves_df.copy()
    has_prev_eval = out["prev_eval"].notna()
    has_delta = out["prev_eval_delta_cp"].notna()
    is_crit = out["is_critical"].fillna(False).astype(bool)

    out["is_sharp_critical"] = is_crit & has_delta & (out["prev_eval_delta_cp"] >= sharp_swing_cp)
    out["is_trivial_forced"] = (
        has_prev_eval
        & (~out["is_sharp_critical"])
        & ((~is_crit) | (has_delta & (out["prev_eval_delta_cp"] <= trivial_swing_cp)))
    )
    return out


def compute_inverse_complexity_timing(
    post_moves_df: pd.DataFrame,
    fast_sec: float = 2.0,
    smooth_eps: float = 0.5,
    sharp_swing_cp: float = 50.0,
    trivial_swing_cp: float = 15.0,
) -> pd.DataFrame:
    """Compute per-``(game_id, color)`` inverse-complexity timing signals after ``ply > 10``.

    Domain intuition:
    - Humans spend *more* time in sharp, contested positions and move quickly in
      already-decided or quiet positions (ratio < 1.0, low fast-sharp fraction).
    - Fixed-depth or constant-pace BOTs often play sharp moves fast (< 2s) and
      spend similar time on trivial vs. critical positions (ratio ~ 1.0 or > 1.0).

    Note: ``smooth_eps`` (0.5s) prevents division by zero when a fast player's
    median sharp-move think time is 0.0s. Missing subsets stay ``NaN`` (no imputation).
    """
    if post_moves_df.empty:
        return pd.DataFrame(
            columns=[
                "game_id",
                "color",
                "frac_sharp_crit_under_2s",
                "trivial_vs_crit_time_ratio",
                "n_sharp_crit_moves",
                "n_trivial_forced_moves",
            ]
        )

    flagged = annotate_inverse_complexity_flags(
        post_moves_df[post_moves_df["ply"] > 10] if "ply" in post_moves_df.columns else post_moves_df,
        sharp_swing_cp=sharp_swing_cp,
        trivial_swing_cp=trivial_swing_cp,
    )

    rows: list[dict[str, Any]] = []
    for (gid, color), grp in flagged.groupby(["game_id", "color"], sort=False):
        sc_tt = grp.loc[
            grp["is_sharp_critical"] & grp["think_time_sec"].notna(),
            "think_time_sec",
        ].to_numpy(dtype=float)
        tr_tt = grp.loc[
            grp["is_trivial_forced"] & grp["think_time_sec"].notna(),
            "think_time_sec",
        ].to_numpy(dtype=float)

        # (a) Fraction of sharp/critical moves played in < 2 seconds.
        frac_fast = float((sc_tt < fast_sec).mean()) if len(sc_tt) > 0 else float("nan")

        # (b) Ratio of median think time on trivial/forced vs. sharp/critical moves.
        if len(sc_tt) > 0 and len(tr_tt) > 0:
            ratio = float((np.median(tr_tt) + smooth_eps) / (np.median(sc_tt) + smooth_eps))
        else:
            ratio = float("nan")

        rows.append(
            {
                "game_id": gid,
                "color": color,
                "frac_sharp_crit_under_2s": frac_fast,
                "trivial_vs_crit_time_ratio": ratio,
                "n_sharp_crit_moves": int(len(sc_tt)),
                "n_trivial_forced_moves": int(len(tr_tt)),
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Signature Feature 2: Maia Human-vs-Engine Divergence (Top-5 Critical Moves)
# ---------------------------------------------------------------------------


def _build_lc0_policy_index_map() -> dict[str, int]:
    """Build a canonical 1,858-entry Lc0 policy head UCI-to-index map (White perspective).

    Exact Lc0 policy decomposition:
    - Queen-like moves (ranks, files, diagonals; includes queen promotions): 1,456
    - Knight moves: 336
    - Underpromotions (to N, B, R from rank 7 -> 8): 66
    Total = 1,456 + 336 + 66 = 1,858 moves.
    """
    moves: list[str] = []

    # 1) Queen-like sliding moves (orthogonal + diagonal).
    queen_dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    for sq in range(64):
        f0, r0 = chess.square_file(sq), chess.square_rank(sq)
        for df, dr in queen_dirs:
            for step in range(1, 8):
                f1, r1 = f0 + df * step, r0 + dr * step
                if 0 <= f1 < 8 and 0 <= r1 < 8:
                    to_sq = chess.square(f1, r1)
                    moves.append(chess.Move(sq, to_sq).uci())
                else:
                    break

    # 2) Knight moves.
    knight_dirs = [(2, 1), (1, 2), (-1, 2), (-2, 1), (-2, -1), (-1, -2), (1, -2), (2, -1)]
    for sq in range(64):
        f0, r0 = chess.square_file(sq), chess.square_rank(sq)
        for df, dr in knight_dirs:
            f1, r1 = f0 + df, r0 + dr
            if 0 <= f1 < 8 and 0 <= r1 < 8:
                to_sq = chess.square(f1, r1)
                moves.append(chess.Move(sq, to_sq).uci())

    # 3) Underpromotions (rank 6 -> rank 7 in 0-indexed coordinates, to N/B/R).
    for f0 in range(8):
        from_sq = chess.square(f0, 6)
        for df in (-1, 0, 1):
            f1 = f0 + df
            if 0 <= f1 < 8:
                to_sq = chess.square(f1, 7)
                for promo_char in ("n", "b", "r"):
                    moves.append(chess.Move(from_sq, to_sq).uci() + promo_char)

    if len(moves) != 1858:
        raise RuntimeError(f"Expected 1858 Lc0 policy entries, got {len(moves)}.")
    return {uci: idx for idx, uci in enumerate(moves)}


_LC0_POLICY_INDEX: dict[str, int] = _build_lc0_policy_index_map()


def uci_to_lc0_policy_index(move: chess.Move, turn: chess.Color) -> int:
    """Map a legal ``chess.Move`` to its canonical Lc0 1,858-move policy index.

    For Black to move, ranks are flipped (``rank -> 7 - rank``) so the board is
    oriented from the active player's perspective (matching Maia/Lc0 convention).
    Queen promotions map to the base pawn push/capture slot.
    """
    from_sq = move.from_square
    to_sq = move.to_square
    if turn == chess.BLACK:
        from_sq = chess.square_mirror(from_sq)
        to_sq = chess.square_mirror(to_sq)

    key = chess.Move(from_sq, to_sq).uci()
    if move.promotion in (chess.KNIGHT, chess.BISHOP, chess.ROOK):
        key += chess.piece_symbol(move.promotion)
    return _LC0_POLICY_INDEX[key]


def encode_fen_to_lc0_planes(board: chess.Board) -> np.ndarray:
    """Encode a ``chess.Board`` into a ``(1, 112, 8, 8)`` float32 Lc0/Maia input tensor.

    Plane layout (side-to-move perspective):
    - Planes 0..11  : current position (us: P,N,B,R,Q,K; them: P,N,B,R,Q,K)
    - Plane  12     : repetition indicator
    - Planes 13..103: remaining 7 history slots (0-filled for single-FEN stateless scoring)
    - Planes 104..107: castling rights (us Q/K, them Q/K)
    - Plane  108    : side-to-move flag (1 if Black originally)
    - Plane  109    : halfmove clock (rule50 count)
    - Plane  110    : reserved zero plane
    - Plane  111    : all-ones plane
    """
    planes = np.zeros((1, 112, 8, 8), dtype=np.float32)
    us = board.turn
    them = not us
    flip = us == chess.BLACK

    piece_order = (
        chess.PAWN,
        chess.KNIGHT,
        chess.BISHOP,
        chess.ROOK,
        chess.QUEEN,
        chess.KING,
    )

    for p_idx, piece_type in enumerate(piece_order):
        for sq in board.pieces(piece_type, us):
            m_sq = chess.square_mirror(sq) if flip else sq
            planes[0, p_idx, chess.square_rank(m_sq), chess.square_file(m_sq)] = 1.0
        for sq in board.pieces(piece_type, them):
            m_sq = chess.square_mirror(sq) if flip else sq
            planes[0, 6 + p_idx, chess.square_rank(m_sq), chess.square_file(m_sq)] = 1.0

    if board.is_repetition(2):
        planes[0, 12, :, :] = 1.0

    # Castling rights oriented to (us, them).
    if board.has_queenside_castling_rights(us):
        planes[0, 104, :, :] = 1.0
    if board.has_kingside_castling_rights(us):
        planes[0, 105, :, :] = 1.0
    if board.has_queenside_castling_rights(them):
        planes[0, 106, :, :] = 1.0
    if board.has_kingside_castling_rights(them):
        planes[0, 107, :, :] = 1.0

    if flip:
        planes[0, 108, :, :] = 1.0
    planes[0, 109, :, :] = float(board.halfmove_clock)
    planes[0, 111, :, :] = 1.0
    return planes


def softmax_legal_policy(policy_logits: np.ndarray, board: chess.Board) -> dict[str, float]:
    """Apply legal-move masking + numerically stable softmax over 1,858 Lc0 logits."""
    logits = np.asarray(policy_logits, dtype=np.float64).reshape(-1)
    if logits.shape[0] < 1858:
        raise ValueError(f"Expected >= 1858 policy logits, got {logits.shape[0]}.")

    legal_moves = list(board.legal_moves)
    if not legal_moves:
        return {}

    idxs = np.array([uci_to_lc0_policy_index(m, board.turn) for m in legal_moves], dtype=int)
    legal_vals = logits[idxs]
    legal_vals = legal_vals - np.max(legal_vals)
    exp_vals = np.exp(legal_vals)
    probs = exp_vals / np.sum(exp_vals)
    return {m.uci(): float(p) for m, p in zip(legal_moves, probs)}


def reconstruct_fens_from_uci(moves_df: pd.DataFrame) -> pd.Series:
    """Replay each game from the starting position to compute ``fen_before`` per ply.

    Returns a Series aligned to ``moves_df.index``. If ``move_uci`` is absent or
    an individual move is malformed/illegal, remaining plies in that game become ``None``.
    """
    result = pd.Series(None, index=moves_df.index, dtype=object)
    if "move_uci" not in moves_df.columns or moves_df.empty:
        return result

    ordered = moves_df.sort_values(["game_id", "ply"])
    for _, grp in ordered.groupby("game_id", sort=False):
        board = chess.Board()
        broken = False
        for row_idx, uci in zip(grp.index, grp["move_uci"]):
            if broken or not isinstance(uci, str) or not uci:
                broken = True
                continue
            try:
                move = chess.Move.from_uci(uci)
            except ValueError:
                broken = True
                continue
            if move not in board.legal_moves:
                broken = True
                continue
            result.at[row_idx] = board.fen()
            board.push(move)

    return result


def select_top_k_critical_moves(
    post_moves_df: pd.DataFrame,
    top_k: int = 5,
) -> pd.DataFrame:
    """Select the top-``k`` highest-leverage critical moves per ``(game_id, color)``.

    Leverage score = ``prev_eval_delta_cp / (1.0 + |prev_eval|)``: prioritizes sharp,
    close-to-equal turning points created by the opponent's previous move where a
    human-vs-engine divergence is most informative.
    """
    if post_moves_df.empty:
        return post_moves_df.copy()

    work = post_moves_df.copy()
    if "ply" in work.columns:
        work = work[work["ply"] > 10].copy()

    crit = work[
        work["is_critical"].fillna(False).astype(bool)
        & work["cpl_cp"].notna()
        & work["prev_eval_delta_cp"].notna()
    ].copy()
    if crit.empty:
        return crit

    crit["leverage_score"] = crit["prev_eval_delta_cp"] / (1.0 + crit["prev_eval"].abs())
    crit = crit.sort_values(
        ["game_id", "color", "leverage_score", "ply"],
        ascending=[True, True, False, True],
    )
    return crit.groupby(["game_id", "color"], sort=False).head(top_k).reset_index(drop=True)


def _check_symmetric_move_availability(
    moves_df: pd.DataFrame,
    col: str,
    max_source_gap: float = 0.50,
) -> tuple[bool, str]:
    """Leakage guard: verify move-string coverage is symmetric across data sources.

    Why this matters: in `eval_subset.parquet`, BOTs come mostly from `lichess_api`
    and humans mostly from `local_pgn_zst`. If one source had `move_uci` populated
    and the other didn't, Maia missingness would leak source/BOT identity directly.
    """
    if col not in moves_df.columns:
        return False, f"column '{col}' missing (re-run fetch_eval_games.py --balance-v25 to capture symmetrically)"

    non_null = moves_df[col].notna()
    overall_rate = float(non_null.mean()) if len(moves_df) else 0.0
    if overall_rate == 0.0:
        return False, f"column '{col}' is 100% null"

    if "source" in moves_df.columns and moves_df["source"].nunique() > 1:
        rates = moves_df.assign(_ok=non_null).groupby("source")["_ok"].mean()
        gap = float(rates.max() - rates.min())
        if gap > max_source_gap:
            detail = ", ".join(f"{s}={r:.1%}" for s, r in rates.items())
            return False, f"asymmetric '{col}' coverage across sources ({detail}) — guarded to prevent leakage"

    return True, f"symmetric '{col}' coverage ({overall_rate:.1%})"


class MaiaDivergenceScorer:
    """Lightweight, cached Maia human-vs-engine divergence scorer.

    Evaluates *only* the top-5 highest-leverage critical moves per ``(game_id, color)``
    using band-matched Maia ONNX weights via lazy-imported ``onnxruntime`` (or an
    injected ``policy_fn(fen_before, elo_band) -> dict[uci, prob]`` for testing).

    Outputs per player-game:
    - ``maia_mean_prob``: mean Maia human probability of the played move.
    - ``maia_inhuman_count``: count of top-5 moves with ``prob < 0.10`` and ``CPL <= 10 cp``.
    - ``maia_inhuman_rate``: ``maia_inhuman_count / n_maia_scored``.

    Gracefully returns ``NaN`` (zero imputation) when ``onnxruntime`` is not installed,
    weights are not cached locally, or ``move_uci``/``fen_before`` is missing/asymmetric.
    """

    def __init__(
        self,
        weights_dir: Path | str = REPO_ROOT / "models" / "maia",
        cache_path: Path | str | None = REPO_ROOT / "data" / "processed" / "maia_cache.parquet",
        policy_fn: Callable[[str, str], dict[str, float]] | None = None,
        inhuman_prob_thr: float = 0.10,
        inhuman_cpl_thr: float = 10.0,
        top_k: int = 5,
    ) -> None:
        self.weights_dir = Path(weights_dir)
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.policy_fn = policy_fn
        self.inhuman_prob_thr = float(inhuman_prob_thr)
        self.inhuman_cpl_thr = float(inhuman_cpl_thr)
        self.top_k = int(top_k)

        self._sessions: dict[str, Any] = {}
        self._ort_checked = False
        self._ort: Any = None
        # Two-level cache keyed by (fen_before, move_uci, maia_model_name).
        self._cache: dict[tuple[str, str, str], float] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self._load_cache()

    def _load_cache(self) -> None:
        if self.cache_path is None or not self.cache_path.exists():
            return
        try:
            cdf = pd.read_parquet(self.cache_path)
            for row in cdf.itertuples(index=False):
                self._cache[(str(row.fen_before), str(row.move_uci), str(row.model_name))] = float(
                    row.maia_prob
                )
        except Exception:
            # Never break the pipeline if a stale/corrupt local cache exists.
            self._cache = {}

    def save_cache(self) -> Path | None:
        """Persist cached Maia move probabilities locally as Parquet."""
        if self.cache_path is None or not self._cache:
            return None
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {"fen_before": k[0], "move_uci": k[1], "model_name": k[2], "maia_prob": v}
            for k, v in self._cache.items()
        ]
        pd.DataFrame(rows).to_parquet(self.cache_path, index=False)
        return self.cache_path

    def _model_name_for_band(self, elo_band: str) -> str:
        return MAIA_ELO_BAND_TO_MODEL.get(str(elo_band), MAIA_ELO_BAND_TO_MODEL["unknown"])

    def _ensure_ort(self) -> bool:
        if self._ort_checked:
            return self._ort is not None
        self._ort_checked = True
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]

            self._ort = ort
        except ImportError:
            self._ort = None
        return self._ort is not None

    def _get_session(self, model_name: str) -> Any | None:
        if model_name in self._sessions:
            return self._sessions[model_name]
        if not self._ensure_ort():
            return None
        weight_path = self.weights_dir / f"{model_name}.onnx"
        if not weight_path.exists():
            return None
        sess = self._ort.InferenceSession(str(weight_path), providers=["CPUExecutionProvider"])
        self._sessions[model_name] = sess
        return sess

    def backend_status(self) -> dict[str, Any]:
        """Inspect whether live Maia scoring is ready without failing if unavailable."""
        if self.policy_fn is not None:
            return {"available": True, "backend": "custom_policy_fn", "reason": "injected policy_fn ready"}

        ort_ok = self._ensure_ort()
        found_weights = sorted(p.stem for p in self.weights_dir.glob("maia-*.onnx")) if self.weights_dir.exists() else []
        if not ort_ok:
            return {
                "available": False,
                "backend": "onnxruntime_missing",
                "found_weights": found_weights,
                "reason": "onnxruntime not installed in .venv (ask before installing); weights cached="
                + str(len(found_weights)),
            }
        if not found_weights:
            return {
                "available": False,
                "backend": "weights_missing",
                "found_weights": [],
                "reason": f"no maia-*.onnx weights found in {self.weights_dir} (run scripts/download_maia_weights.sh)",
            }
        return {
            "available": True,
            "backend": "onnxruntime",
            "found_weights": found_weights,
            "reason": f"onnxruntime ready with {len(found_weights)} cached weight(s)",
        }

    def score_move(self, fen_before: str, move_uci: str, elo_band: str) -> float:
        """Return ``P_maia(move_uci | fen_before, elo_band)`` using cache when possible."""
        model_name = self._model_name_for_band(elo_band)
        cache_key = (str(fen_before), str(move_uci), model_name)
        if cache_key in self._cache:
            self.cache_hits += 1
            return self._cache[cache_key]

        self.cache_misses += 1
        prob = float("nan")

        if self.policy_fn is not None:
            dist = self.policy_fn(fen_before, elo_band)
            if isinstance(dist, dict) and move_uci in dist:
                prob = float(np.clip(dist[move_uci], 0.0, 1.0))
        else:
            sess = self._get_session(model_name)
            if sess is None:
                return float("nan")
            board = chess.Board(fen_before)
            planes = encode_fen_to_lc0_planes(board)
            input_name = sess.get_inputs()[0].name
            outputs = sess.run(None, {input_name: planes})
            # Lc0 ONNX exports return policy logits as output[0] of shape (1, 1858).
            dist = softmax_legal_policy(outputs[0][0], board)
            if move_uci in dist:
                prob = float(np.clip(dist[move_uci], 0.0, 1.0))

        if np.isfinite(prob):
            self._cache[cache_key] = prob
        return prob

    def _warm_cache_batched_onnx(
        self,
        pending: list[tuple[str, str, str]],
        batch_size: int = 64,
    ) -> None:
        """Batch-score uncached `(fen_before, move_uci, model_name)` triples via ONNXRuntime."""
        if not pending or self.policy_fn is not None:
            return

        # Deduplicate while grouping by model_name so each ONNX session runs in batches.
        by_model: dict[str, list[tuple[str, str]]] = {}
        seen: set[tuple[str, str, str]] = set()
        for fen, uci, model_name in pending:
            key = (fen, uci, model_name)
            if key in self._cache or key in seen:
                continue
            seen.add(key)
            by_model.setdefault(model_name, []).append((fen, uci))

        for model_name, items in by_model.items():
            sess = self._get_session(model_name)
            if sess is None:
                continue
            input_name = sess.get_inputs()[0].name
            # Group by unique FEN so identical positions aren't evaluated twice.
            fen_to_ucis: dict[str, list[str]] = {}
            for fen, uci in items:
                fen_to_ucis.setdefault(fen, []).append(uci)
            unique_fens = list(fen_to_ucis.keys())

            for start in range(0, len(unique_fens), batch_size):
                chunk_fens = unique_fens[start : start + batch_size]
                boards = [chess.Board(f) for f in chunk_fens]
                batch_planes = np.concatenate([encode_fen_to_lc0_planes(b) for b in boards], axis=0)
                logits_batch = sess.run(None, {input_name: batch_planes})[0]
                for fen, board, logits in zip(chunk_fens, boards, logits_batch):
                    dist = softmax_legal_policy(logits, board)
                    for uci in fen_to_ucis[fen]:
                        self.cache_misses += 1
                        if uci in dist:
                            self._cache[(fen, uci, model_name)] = float(np.clip(dist[uci], 0.0, 1.0))

    def score_player_games(
        self,
        moves_df: pd.DataFrame,
        post_moves_df: pd.DataFrame,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Score top-5 highest-leverage critical moves per ``(game_id, color)``."""
        empty_df = pd.DataFrame(
            columns=[
                "game_id",
                "color",
                "maia_mean_prob",
                "maia_inhuman_count",
                "maia_inhuman_rate",
                "n_maia_scored",
            ]
        )

        # Guard 1: check backend availability.
        b_status = self.backend_status()
        if not b_status["available"]:
            return empty_df, {**b_status, "n_scored_moves": 0, "cache_hits": self.cache_hits, "cache_misses": self.cache_misses}

        # Guard 2: check symmetric move_uci / fen_before availability across sources.
        has_fen_col = "fen_before" in post_moves_df.columns or "fen_before" in moves_df.columns
        move_col = "fen_before" if has_fen_col else "move_uci"
        sym_ok, sym_reason = _check_symmetric_move_availability(moves_df, move_col)
        if not sym_ok:
            return empty_df, {
                "available": False,
                "backend": b_status["backend"],
                "reason": sym_reason,
                "n_scored_moves": 0,
                "cache_hits": self.cache_hits,
                "cache_misses": self.cache_misses,
            }

        # Prepare post-opening rows with fen_before + move_uci.
        work_post = post_moves_df.copy()
        if "fen_before" not in work_post.columns:
            if "fen_before" in moves_df.columns:
                fen_map = moves_df[["game_id", "ply", "fen_before"]].drop_duplicates(["game_id", "ply"])
                work_post = work_post.merge(fen_map, on=["game_id", "ply"], how="left")
            else:
                fen_series = reconstruct_fens_from_uci(moves_df)
                fen_df = moves_df[["game_id", "ply"]].copy()
                fen_df["fen_before"] = fen_series.to_numpy()
                work_post = work_post.merge(
                    fen_df.drop_duplicates(["game_id", "ply"]), on=["game_id", "ply"], how="left"
                )
        if "move_uci" not in work_post.columns and "move_uci" in moves_df.columns:
            uci_map = moves_df[["game_id", "ply", "move_uci"]].drop_duplicates(["game_id", "ply"])
            work_post = work_post.merge(uci_map, on=["game_id", "ply"], how="left")

        top_crit = select_top_k_critical_moves(work_post, top_k=self.top_k)
        if top_crit.empty:
            return empty_df, {
                "available": True,
                "backend": b_status["backend"],
                "reason": "no critical moves with finite evals",
                "n_scored_moves": 0,
                "cache_hits": self.cache_hits,
                "cache_misses": self.cache_misses,
            }

        # Warm the cache in fast ONNX batches before aggregating per player-game.
        if self.policy_fn is None:
            pending: list[tuple[str, str, str]] = []
            for m in top_crit.itertuples(index=False):
                fen = getattr(m, "fen_before", None)
                uci = getattr(m, "move_uci", None)
                if isinstance(fen, str) and isinstance(uci, str) and fen and uci:
                    band = str(getattr(m, "elo_band", "unknown"))
                    pending.append((fen, uci, self._model_name_for_band(band)))
            self._warm_cache_batched_onnx(pending, batch_size=64)

        rows: list[dict[str, Any]] = []
        total_scored = 0
        for (gid, color), grp in top_crit.groupby(["game_id", "color"], sort=False):
            probs: list[float] = []
            inhuman_hits = 0
            for m in grp.itertuples(index=False):
                fen = getattr(m, "fen_before", None)
                uci = getattr(m, "move_uci", None)
                band = str(getattr(m, "elo_band", "unknown"))
                cpl = float(getattr(m, "cpl_cp", np.nan))
                if not isinstance(fen, str) or not isinstance(uci, str) or not fen or not uci:
                    continue
                p_val = self.score_move(fen, uci, band)
                if np.isfinite(p_val):
                    probs.append(p_val)
                    total_scored += 1
                    if p_val < self.inhuman_prob_thr and np.isfinite(cpl) and cpl <= self.inhuman_cpl_thr:
                        inhuman_hits += 1

            if probs:
                rows.append(
                    {
                        "game_id": gid,
                        "color": color,
                        "maia_mean_prob": float(np.mean(probs)),
                        "maia_inhuman_count": float(inhuman_hits),
                        "maia_inhuman_rate": float(inhuman_hits / len(probs)),
                        "n_maia_scored": int(len(probs)),
                    }
                )

        if self.policy_fn is None:
            self.save_cache()

        return pd.DataFrame(rows), {
            "available": True,
            "backend": b_status["backend"],
            "reason": f"{b_status['reason']}; {sym_reason}",
            "n_scored_moves": total_scored,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
        }


# ---------------------------------------------------------------------------
# Combined v2.5 Aggregation, Modeling, Calibration & Artifact Export
# ---------------------------------------------------------------------------


def aggregate_v25_player_games(
    moves_split_df: pd.DataFrame,
    min_ply: int = 11,
    cpl_cap_cp: float = 1000.0,
    critical_eval_pawns: float = 3.0,
    fast_sec: float = 2.0,
    sharp_swing_cp: float = 50.0,
    trivial_swing_cp: float = 15.0,
    maia_scorer: MaiaDivergenceScorer | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Aggregate one split into v2.5 player-game features (v2 + inv-complexity + Maia).

    Runs strictly per ``(game_id, color)`` so calling independently on train / val / test
    guarantees zero cross-split leakage.
    """
    pg_df, post_moves = aggregate_v2_player_games(
        moves_split_df,
        min_ply=min_ply,
        cpl_cap_cp=cpl_cap_cp,
        critical_eval_pawns=critical_eval_pawns,
    )

    # Carry/compute human-mimicry BOT flag (strictly False for all human rows).
    if "is_human_mimic_bot" in moves_split_df.columns:
        mimic_map = (
            moves_split_df.assign(
                color=np.where(moves_split_df["is_white"] == 1, "white", "black")
            )
            .groupby(["game_id", "color"], as_index=False)["is_human_mimic_bot"]
            .max()
        )
        pg_df = pg_df.merge(mimic_map, on=["game_id", "color"], how="left")
        pg_df["is_human_mimic_bot"] = (
            pg_df["is_human_mimic_bot"].fillna(False).astype(bool) & (pg_df["is_bot"] == 1)
        )
    else:
        pg_df["is_human_mimic_bot"] = tag_human_mimic_bots(pg_df)

    # Signature Feature 1: Inverse-Complexity Timing.
    inv_df = compute_inverse_complexity_timing(
        post_moves,
        fast_sec=fast_sec,
        sharp_swing_cp=sharp_swing_cp,
        trivial_swing_cp=trivial_swing_cp,
    )
    pg_df = pg_df.merge(inv_df, on=["game_id", "color"], how="left")

    # Signature Feature 2: Top-5 Critical Maia Divergence (NaN if unavailable/asymmetric).
    scorer = maia_scorer if maia_scorer is not None else MaiaDivergenceScorer()
    maia_df, maia_status = scorer.score_player_games(moves_split_df, post_moves)
    if not maia_df.empty:
        pg_df = pg_df.merge(maia_df, on=["game_id", "color"], how="left")
    else:
        for col in MAIA_DIVERGENCE_FEATURES:
            pg_df[col] = np.nan
        pg_df["n_maia_scored"] = 0

    pg_df["n_maia_scored"] = pg_df["n_maia_scored"].fillna(0).astype(int)

    # Guardrail: confirm zero format metadata leaked into the feature table.
    leaked = set(FORMAT_METADATA_COLS) & set(pg_df.columns)
    if leaked:
        raise AssertionError(f"Format metadata must not appear in v2.5 features: {leaked}")

    return pg_df, post_moves, maia_status


def build_v25_preprocessor(include_maia: bool = True) -> ColumnTransformer:
    """Build leakage-safe ``ColumnTransformer`` for v2.5 (zero imputation, pandas output).

    Signal 1: 13 proven timing features + 2 train-only Elo-band human z-scores for
              inverse-complexity timing (`frac_sharp_crit_under_2s_z`,
              `trivial_vs_crit_time_ratio_z`) so fast 2500+ blitz humans are normalized
              against their own rating band rather than penalized globally.
    Signal 2: 12 train-only Elo-band human IPR z-scores (overall + critical CPL).
    Signal 3: 3 Maia human-vs-engine divergence features (top-5 critical moves).
    """
    transformers: list[tuple[str, Any, list[str]]] = [
        ("timing", "passthrough", list(TIMING_FEATURES)),
        (
            "inv_complexity_z",
            EloBandIPRNormalizer(
                cols=INVERSE_COMPLEXITY_TIMING_FEATURES,
                elo_band_col="elo_band",
                human_only=True,
            ),
            ["elo_band"] + list(INVERSE_COMPLEXITY_TIMING_FEATURES),
        ),
        (
            "ipr",
            EloBandIPRNormalizer(cols=RAW_CPL_FEATURES, elo_band_col="elo_band", human_only=True),
            ["elo_band"] + list(RAW_CPL_FEATURES),
        ),
    ]
    if include_maia:
        transformers.append(("maia", "passthrough", list(MAIA_DIVERGENCE_FEATURES)))

    ct = ColumnTransformer(transformers=transformers, verbose_feature_names_out=False)
    ct.set_output(transform="pandas")
    return ct


def tune_v25_xgb_group_cv(
    train_pg_df: pd.DataFrame,
    param_candidates: list[dict[str, Any]] | None = None,
    n_splits: int = 5,
    target_fpr: float = 0.01,
    include_maia: bool = True,
    random_state: int = 42,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Tune v2.5 XGBoost strictly inside ``train_pg_df`` via username-grouped CV."""
    candidates = param_candidates if param_candidates is not None else get_default_xgb_tuning_grid()
    y_train = train_pg_df["is_bot"].to_numpy(dtype=int)
    groups = train_pg_df["player_username"].to_numpy()
    mask_2500 = (train_pg_df["elo_band"].astype(str) == "2500+").to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_splits = list(sgkf.split(train_pg_df, y_train, groups=groups))

    from sklearn.metrics import average_precision_score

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
                    ("preprocess", build_v25_preprocessor(include_maia=include_maia)),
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
        rec_2500, _ = (
            compute_recall_at_max_fpr(y_train[mask_2500], oof_prob[mask_2500], max_fpr=target_fpr)
            if mask_2500.any()
            else (float("nan"), float("nan"))
        )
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
    return dict(candidates[best_cand_id]), results_df


def fit_uncalibrated_and_calibrated_v25(
    train_pg_df: pd.DataFrame,
    best_params: dict[str, Any],
    n_splits: int = 5,
    include_maia: bool = True,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit uncalibrated and Platt-sigmoid-calibrated v2.5 model strictly on ``train_pg_df``."""
    y_train = train_pg_df["is_bot"].to_numpy(dtype=int)
    groups = train_pg_df["player_username"].to_numpy()
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = n_neg / max(1, n_pos)
    prior_bot_rate = float(n_pos / len(y_train))

    base_pipeline = Pipeline(
        [
            ("preprocess", build_v25_preprocessor(include_maia=include_maia)),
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

    # ensemble=False preserves exact monotonic sigmoid calibration over train OOF predictions.
    calibrated_model = CalibratedClassifierCV(
        estimator=clone(base_pipeline),
        method="sigmoid",
        cv=cv_splits,
        ensemble=False,
    )
    calibrated_model.fit(train_pg_df, y_train)

    fitted_pipeline = calibrated_model.calibrated_classifiers_[0].estimator
    preprocess = fitted_pipeline.named_steps["preprocess"]
    ipr_normalizer = preprocess.named_transformers_["ipr"]
    inv_complexity_normalizer = preprocess.named_transformers_["inv_complexity_z"]
    timing_ref = fit_human_timing_reference(train_pg_df)

    return {
        "uncalibrated_pipeline": uncalibrated_pipeline,
        "calibrated_model": calibrated_model,
        "fitted_pipeline": fitted_pipeline,
        "ipr_normalizer": ipr_normalizer,
        "inv_complexity_normalizer": inv_complexity_normalizer,
        "timing_ref": timing_ref,
        "prior_bot_rate": prior_bot_rate,
        "scale_pos_weight": float(scale_pos_weight),
        "best_params": dict(best_params),
        "feature_names": list(V25_COMBINED_FEATURES if include_maia else (V25_TIMING_FEATURES + IPR_Z_FEATURES)),
    }


def save_v25_detector_artifact(
    output_path: Path | str,
    calibrated_model: Any,
    ipr_normalizer: EloBandIPRNormalizer,
    inv_complexity_normalizer: EloBandIPRNormalizer,
    timing_ref: dict[str, dict[str, float]],
    prior_bot_rate: float,
    single_game_threshold: float,
    account_rollup_thresholds: dict[int, float],
    best_params: dict[str, Any],
    damping_alpha: float = 1.0,
    maia_config: dict[str, Any] | None = None,
    feature_names: Sequence[str] = V25_COMBINED_FEATURES,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Export the frozen calibrated v2.5 detector bundle via joblib."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fnames = list(feature_names)
    leaked = set(FORMAT_METADATA_COLS) & set(fnames)
    if leaked:
        raise ValueError(f"Format metadata found in feature_names: {leaked}")

    default_maia_cfg = {
        "elo_band_to_model": dict(MAIA_ELO_BAND_TO_MODEL),
        "top_k_critical_moves": 5,
        "inhuman_prob_thr": 0.10,
        "inhuman_cpl_thr": 10.0,
        "weights_dir": "models/maia",
    }
    if maia_config:
        default_maia_cfg.update(maia_config)

    bundle = {
        "artifact_version": "v2.5",
        "calibrated_model": calibrated_model,
        "ipr_normalizer": ipr_normalizer,
        "inv_complexity_normalizer": inv_complexity_normalizer,
        "elo_band_baseline_stats": ipr_normalizer.band_stats_,
        "elo_band_global_stats": ipr_normalizer.global_stats_,
        "inv_complexity_baseline_stats": inv_complexity_normalizer.band_stats_,
        "inv_complexity_global_stats": inv_complexity_normalizer.global_stats_,
        "timing_reference": timing_ref,
        "maia_config": default_maia_cfg,
        "feature_names": fnames,
        "timing_features": list(V25_TIMING_FEATURES),
        "inverse_complexity_features": list(INVERSE_COMPLEXITY_TIMING_FEATURES),
        "inverse_complexity_z_features": list(INVERSE_COMPLEXITY_Z_FEATURES),
        "raw_cpl_features": list(RAW_CPL_FEATURES),
        "ipr_z_features": list(IPR_Z_FEATURES),
        "maia_features": list(MAIA_DIVERGENCE_FEATURES),
        "prior_bot_rate": float(prior_bot_rate),
        "damping_alpha": float(damping_alpha),
        "single_game_threshold": float(single_game_threshold),
        "account_rollup_thresholds": {int(k): float(v) for k, v in account_rollup_thresholds.items()},
        # Keep `threshold` alias for compatibility with v2 scoring helpers.
        "threshold": float(single_game_threshold),
        "best_params": dict(best_params),
        "metadata": dict(metadata) if metadata is not None else {},
    }
    joblib.dump(bundle, out)
    return out


def format_game_report(
    pg_row: pd.Series | dict[str, Any],
    moves_df: pd.DataFrame,
    score: float,
    threshold: float,
    ipr_normalizer: EloBandIPRNormalizer,
    timing_ref: dict[str, dict[str, float]],
    inv_complexity_normalizer: EloBandIPRNormalizer | None = None,
    top_k_moves: int = 3,
) -> str:
    """Render a v2.5 diagnostic breakdown for one ``(game_id, color)`` player-game.

    Covers all three standout signals (Timing + Elo-Normalized Inverse-Complexity,
    IPR Move Quality, and Live Maia Human-vs-Engine Divergence) plus the top
    ``top_k_moves`` most anomalous post-opening moves.
    """
    row = pd.Series(pg_row) if not isinstance(pg_row, pd.Series) else pg_row
    game_id = str(row["game_id"])
    color = str(row["color"])
    band = str(row.get("elo_band", "unknown"))
    username = str(row.get("player_username", "unknown"))
    elo = row.get("player_elo", float("nan"))
    n_post = int(row.get("n_moves_post_open", 0))
    n_crit = int(row.get("n_crit_moves", 0))
    true_label = row.get("is_bot", None)
    status = "FLAGGED FOR REVIEW" if score >= threshold else "BELOW THRESHOLD"

    lines: list[str] = [
        "=" * 78,
        f"v2.5 PLAYER-GAME DIAGNOSTIC REPORT | {game_id} ({color})",
        "=" * 78,
        f"Account        : {username} | Elo: {_fmt_num(elo, '.0f')} ({band})",
        f"Post-open moves: {n_post} total (ply > 10) | {n_crit} critical (|eval| <= 300 cp)",
        f"Screening score: {score:.4f} vs. threshold {threshold:.4f}  -->  [{status}]",
    ]
    if true_label is not None and np.isfinite(float(true_label)):
        mimic_tag = " [human-mimicry BOT]" if bool(row.get("is_human_mimic_bot", False)) else ""
        label_str = f"BOT (1){mimic_tag}" if int(true_label) == 1 else "Human (0)"
        lines.append(f"Ground truth   : {label_str}")
    lines.append("Note           : Single-game score is a screening signal; combine across games via account rollup.")

    # Signal 1: Timing cadence + Elo-normalized inverse-complexity timing.
    b_tref = timing_ref.get(band, timing_ref.get("__global__", {}))
    lines.extend(["", "Signal 1 — Timing Cadence & Elo-Normalized Inverse-Complexity", "-" * 78])
    for metric, label, fmt in (
        ("think_time_entropy", "Think-time entropy (bits)", ".2f"),
        ("think_time_lag1_autocorr", "Lag-1 autocorrelation", ".3f"),
        ("complexity_time_corr", "Complexity-time corr (rho)", ".3f"),
        ("think_time_median", "Median think time (s)", ".1f"),
        ("frac_moves_under_1s", "Fraction < 1s", ".3f"),
        ("clock_pressure_shift", "Clock-pressure shift (s)", "+.2f"),
    ):
        val = row.get(metric, float("nan"))
        ref_val = b_tref.get(metric, float("nan"))
        lines.append(
            f"  {label:<30}: {_fmt_num(val, fmt):>8}   (human {band} med: {_fmt_num(ref_val, fmt):>8})"
        )

    inv_z_row = (
        inv_complexity_normalizer.transform(row.to_frame().T).iloc[0]
        if inv_complexity_normalizer is not None
        else pd.Series(dtype=float)
    )
    inv_band_stats = (
        inv_complexity_normalizer.band_stats_.get(band, inv_complexity_normalizer.global_stats_)
        if inv_complexity_normalizer is not None
        else {}
    )
    for metric, label, fmt in (
        ("frac_sharp_crit_under_2s", "Sharp/crit <2s frac (Elo z)", ".3f"),
        ("trivial_vs_crit_time_ratio", "Trivial/crit time ratio (Elo z)", ".3f"),
    ):
        val = row.get(metric, float("nan"))
        z_val = inv_z_row.get(f"{metric}_z", float("nan"))
        st = inv_band_stats.get(metric)
        if st is not None:
            lines.append(
                f"  {label:<30}: {_fmt_num(val, fmt):>8}  z={_fmt_num(z_val, '+.2f'):>6}   "
                f"(human {band}: {_fmt_num(st['mean'], fmt)} +/- {_fmt_num(st['std'], fmt)})"
            )
        else:
            lines.append(f"  {label:<30}: {_fmt_num(val, fmt):>8}  z={_fmt_num(z_val, '+.2f'):>6}")

    # Signal 2: IPR move quality z-scores.
    band_ipr = ipr_normalizer.band_stats_.get(band, ipr_normalizer.global_stats_)
    z_row = ipr_normalizer.transform(row.to_frame().T).iloc[0]
    crit_z = z_row.get("crit_cpl_mean_z", float("nan"))
    if np.isfinite(crit_z):
        direction = "stronger (lower CPL)" if crit_z < 0 else "weaker (higher CPL)"
        headline = f"  IPR Surprise (crit CPL mean): {crit_z:+.2f} SD  [{direction} than {band} humans]"
    else:
        headline = "  IPR Surprise (crit CPL mean): n/a (no finite critical-position evals)"

    lines.extend(["", "Signal 2 — IPR Move Quality (vs. train human Elo-band expectation)", "-" * 78, headline])
    for metric, label, fmt in (
        ("cpl_mean", "Overall CPL mean (cp)", ".1f"),
        ("cpl_median", "Overall CPL median (cp)", ".1f"),
        ("frac_cpl_le_10", "Overall near-exact (<=10cp)", ".3f"),
        ("crit_cpl_mean", "Critical CPL mean (cp)", ".1f"),
        ("crit_cpl_median", "Critical CPL median (cp)", ".1f"),
        ("crit_frac_cpl_le_10", "Critical near-exact (<=10cp)", ".3f"),
    ):
        val = row.get(metric, float("nan"))
        z_val = z_row.get(f"{metric}_z", float("nan"))
        st = band_ipr[metric]
        lines.append(
            f"  {label:<30}: {_fmt_num(val, fmt):>8}  z={_fmt_num(z_val, '+.2f'):>6}   "
            f"(human {band}: {_fmt_num(st['mean'], fmt)} +/- {_fmt_num(st['std'], fmt)})"
        )

    # Signal 3: Live Maia human-vs-engine divergence (top-5 critical moves).
    maia_model = MAIA_ELO_BAND_TO_MODEL.get(band, MAIA_ELO_BAND_TO_MODEL["unknown"])
    n_maia = int(row.get("n_maia_scored", 0)) if np.isfinite(float(row.get("n_maia_scored", 0))) else 0
    lines.extend(["", f"Signal 3 — Maia Human-vs-Engine Divergence (Top-5 Critical Moves | {maia_model})", "-" * 78])
    lines.append(f"  Scored critical moves         : {n_maia:>8}")
    lines.append(f"  Mean Maia human prob          : {_fmt_num(row.get('maia_mean_prob', float('nan')), '.3f'):>8}")
    lines.append(
        f"  Inhuman moves (P<0.10,CPL<=10): {_fmt_num(row.get('maia_inhuman_count', float('nan')), '.0f'):>8}   "
        f"(rate: {_fmt_num(row.get('maia_inhuman_rate', float('nan')), '.3f')})"
    )

    # Top anomalous post-opening moves.
    mv = moves_df[moves_df["game_id"] == game_id].copy()
    if "color" in mv.columns:
        mv = mv[mv["color"] == color].copy()
    else:
        is_w = 1 if color == "white" else 0
        mv = mv[mv["is_white"] == is_w].copy()
    if "cpl_cp" not in mv.columns or "prev_eval_delta_cp" not in mv.columns:
        full_game = moves_df[moves_df["game_id"] == game_id].copy()
        annotated_game = annotate_move_eval_signals(full_game)
        is_w = 1 if color == "white" else 0
        mv = annotated_game[annotated_game["is_white"] == is_w].copy()

    top_moves = select_anomalous_moves(mv, top_k=top_k_moves)
    lines.extend(["", f"Top {top_k_moves} Most Anomalous Post-Opening Moves (ply > 10)", "-" * 78])
    if top_moves.empty:
        lines.append("  No post-opening moves available.")
    else:
        for idx, m in top_moves.iterrows():
            ply = int(m["ply"])
            move_no = (ply + 1) // 2
            side_dot = "." if int(m["is_white"]) == 1 else "..."
            uci_str = f" {m['move_uci']}" if "move_uci" in m and isinstance(m["move_uci"], str) else ""
            prev_ev = m.get("prev_eval", float("nan"))
            curr_ev = m.get("eval_cp", float("nan"))
            swing = m.get("eval_swing_cp", float("nan"))
            prev_d = m.get("prev_eval_delta_cp", float("nan"))
            cpl = m.get("cpl_cp", float("nan"))
            tt = m.get("think_time_sec", float("nan"))
            crit_tag = "CRIT" if bool(m.get("is_critical", False)) else "    "
            lines.append(
                f"  #{idx + 1} ply {ply:>3} ({move_no}{side_dot}{uci_str}) [{crit_tag}] | "
                f"eval {_fmt_num(prev_ev, '+.2f')} -> {_fmt_num(curr_ev, '+.2f')} "
                f"(swing {_fmt_num(swing, '+.0f')} cp) | "
                f"CPL {_fmt_num(cpl, '.0f')} cp | t={_fmt_num(tt, '.1f')}s | prev |dEval| {_fmt_num(prev_d, '.0f')} cp"
            )
            lines.append(f"      reason: {m['anomaly_reason']}")

    lines.append("=" * 78)
    return "\n".join(lines)


def load_v25_detector_artifact(path: Path | str) -> dict[str, Any]:
    """Load and validate an exported v2.5 detector joblib bundle."""
    bundle = joblib.load(Path(path))
    if not isinstance(bundle, dict):
        raise TypeError("Expected exported v2.5 artifact to be a dict bundle.")
    missing = [k for k in REQUIRED_V25_ARTIFACT_KEYS if k not in bundle]
    if missing:
        raise ValueError(f"Exported v2.5 artifact is missing required keys: {missing}")
    return bundle


def score_v25_player_games(
    artifact: dict[str, Any],
    pg_df: pd.DataFrame,
) -> pd.DataFrame:
    """Score player-game rows using an exported v2.5 detector artifact."""
    probs = artifact["calibrated_model"].predict_proba(pg_df)[:, 1]
    thr = float(artifact["single_game_threshold"])

    id_cols = [
        c
        for c in ("game_id", "color", "player_username", "elo_band", "is_bot", "is_human_mimic_bot", "source")
        if c in pg_df.columns
    ]
    out = pg_df[id_cols].copy().reset_index(drop=True)
    out["bot_score"] = probs
    out["threshold"] = thr
    out["is_flagged"] = probs >= thr
    return out
