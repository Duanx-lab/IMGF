import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline import align_and_merge_dm_embeddings
from real_cohort_analysis import split_all_missing


class RealCohortTests(unittest.TestCase):
    def test_missing_split_preserves_union_and_requested_common_count(self):
        ids = [f"P{number:02d}" for number in range(10)]
        omics = {
            name: pd.DataFrame(np.arange(30).reshape(10, 3), index=ids)
            for name in ["mRNA", "Methylation", "miRNA"]
        }
        views, mask = split_all_missing(
            omics, ["mRNA", "Methylation", "miRNA"], 0.6, 42
        )
        self.assertEqual(int(mask.all(axis=1).sum()), 6)
        self.assertTrue(mask.any(axis=1).all())
        self.assertEqual(set().union(*(set(view.index) for view in views)), set(ids))

    def test_dm_merge_aligns_and_unifies_patient_ids(self):
        first = pd.DataFrame(
            [[-1.0, -1.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            index=["a", "b", "c", "d"], columns=["DC1", "DC2"]
        )
        second = pd.DataFrame(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            index=["b", "c", "d", "e"], columns=["DC1", "DC2"]
        )
        merged, aligned, info = align_and_merge_dm_embeddings(
            [first, second], ["mRNA", "Methylation"]
        )
        self.assertEqual(merged.index.tolist(), ["a", "b", "c", "d", "e"])
        np.testing.assert_allclose(
            merged.loc[["b", "c", "d"]],
            first.loc[["b", "c", "d"]],
            atol=1e-12,
        )
        self.assertEqual(info["union_samples"], 5)
        self.assertEqual(info["coverage_counts"], {"1": 2, "2": 3})
        self.assertEqual(len(aligned), 2)


if __name__ == "__main__":
    unittest.main()
