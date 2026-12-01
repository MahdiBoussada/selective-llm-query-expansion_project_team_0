import os
import sys
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from eval import sanitize_french_query


def test_sanitize_preserves_french_accents_and_strips_punctuation():
    assert sanitize_french_query("L'état d'urgence : réforme-2024 ?") == "l état d urgence réforme 2024"
    assert sanitize_french_query("  blanquette   de   veau! ") == "blanquette de veau"


def test_query_allocation_is_disjoint():
    alloc_path = os.path.join(REPO_ROOT, "data", "query_allocation.csv")
    df = pd.read_csv(alloc_path, dtype=str)
    assert set(df["team"].unique()) == {"Team_1", "Team_2", "Team_3", "Team_4", "Team_5"}
    assert df["qid"].is_unique, "Duplicate query IDs found across teams!"
    assert len(df) > 0
