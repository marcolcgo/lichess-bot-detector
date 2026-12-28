from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GroupShuffleSplit


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_project_layout_exists():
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
    df = pd.DataFrame(
        {
            "game_id": ["g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"],
            "elo": [1200, 1200, 1500, 1500, 1800, 1800, 2100, 2100],
            "label": [0, 0, 0, 1, 0, 0, 1, 1],
        }
    )

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(df[["elo"]], df["label"], df["game_id"]))

    train_games = set(df.iloc[train_idx]["game_id"])
    test_games = set(df.iloc[test_idx]["game_id"])
    assert train_games.isdisjoint(test_games)

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(df.iloc[train_idx][["elo"]], df.iloc[train_idx]["label"])
    preds = baseline.predict(df.iloc[test_idx][["elo"]])

    assert preds.shape == (len(test_idx),)
    assert set(np.unique(preds)).issubset({0, 1})
