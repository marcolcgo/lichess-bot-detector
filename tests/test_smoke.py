from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GroupShuffleSplit


# Resolve the project root folder from this file's location (tests/test_smoke.py -> repo root)
REPO_ROOT = Path(__file__).resolve().parent.parent


def test_project_layout_exists():
    # Sanity check: verify the expected starter folders and README are present
    for rel_path in (
        "src",
        "tests",
        "notebooks",
        "models",
        "data/raw",
        "data/processed",
        "README.md",
    ):
        assert (REPO_ROOT / rel_path).exists(), f"Missing {rel_path}"


def test_group_split_and_dummy_baseline_smoke():
    # Tiny synthetic dataset: each game_id has multiple moves (rows),
    # mimicking real chess data where moves from the same game are related.
    df = pd.DataFrame(
        {
            "game_id": ["g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"],
            "elo": [1200, 1200, 1500, 1500, 1800, 1800, 2100, 2100],
            "label": [0, 0, 0, 1, 0, 0, 1, 1],
        }
    )

    # Split by game_id (not random rows) so moves from the same game never appear
    # in both train and test sets, which would cause data leakage.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(df[["elo"]], df["label"], df["game_id"]))

    # Confirm zero overlap between training games and test games
    train_games = set(df.iloc[train_idx]["game_id"])
    test_games = set(df.iloc[test_idx]["game_id"])
    assert train_games.isdisjoint(test_games)

    # Majority-class dummy baseline: always predicts the most common label in train.
    # Real ML models should beat this floor to prove they learned something useful.
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(df.iloc[train_idx][["elo"]], df.iloc[train_idx]["label"])
    preds = baseline.predict(df.iloc[test_idx][["elo"]])

    # Check output shape matches the test set and predictions are valid binary labels
    assert preds.shape == (len(test_idx),)
    assert set(np.unique(preds)).issubset({0, 1})
