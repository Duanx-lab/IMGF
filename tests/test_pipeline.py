"""Meaningful ID, missingness, and diffusion regression tests."""
import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline import (split_views, diffusion_map,
                      align_and_merge_dm_embeddings, evaluate)


class PipelineTests(unittest.TestCase):
    def test_missingness_and_id_preservation(self):
        ids = [f"person{i:03}" for i in range(50)]
        data = [pd.DataFrame(np.arange(150).reshape(50, 3), index=ids)] * 3
        for s in ["all_missing", "mRNA_complete", "Protein_complete", "Methyl_complete"]:
            views, mask = split_views(data, s, .3, 42)
            self.assertEqual(int(mask.all(axis=1).sum()), 15)
            self.assertTrue(mask.any(axis=1).all())
            self.assertEqual(set().union(*(set(v.index) for v in views)), set(ids))
            self.assertTrue(all(len(v) < 50 for v in views) if s == "all_missing" else sum(len(v) == 50 for v in views) == 1)
            self.assertTrue(all(v.equals(data[i].loc[v.index]) for i, v in enumerate(views)))

    def test_degenerate_diffusion_is_detectable(self):
        embedding, info = diffusion_map(pd.DataFrame(np.ones((20, 20))), 9)
        self.assertEqual(info["rank"], 0)
        self.assertEqual(info["positive_nontrivial_components"], 0)

    def test_dm_embeddings_align_and_merge_by_id(self):
        rng = np.random.RandomState(7)
        ids = list("abcdefgh")
        master = pd.DataFrame(rng.normal(size=(8, 3)), index=ids,
                              columns=["DC1", "DC2", "DC3"])
        reference = master.loc[list("abcdef")]
        orthogonal, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        target = pd.DataFrame(master.loc[list("cdefgh")].values @ orthogonal * 2.5 +
                              np.array([4.0, -2.0, 1.5]),
                              index=list("cdefgh"), columns=master.columns)
        merged, aligned, info = align_and_merge_dm_embeddings(
            [reference, target.iloc[::-1]], ["reference", "target"])
        np.testing.assert_allclose(merged.loc[ids].values, master.loc[ids].values,
                                   atol=1e-10)
        np.testing.assert_allclose(aligned[1].loc[list("cdefgh")].values,
                                   master.loc[list("cdefgh")].values, atol=1e-10)
        self.assertEqual(info["reference_modality"], "reference")
        self.assertEqual(info["coverage_counts"], {"1": 4, "2": 4})

    def test_scores_align_by_identity(self):
        truth = pd.Series([1, 1, 2, 2], index=["a", "b", "c", "d"])
        self.assertEqual(evaluate(["d", "a", "c", "b"], [0, 1, 0, 1], truth)["NMI"], 1)
        with self.assertRaises(ValueError): evaluate(["a"] * 4, [1]*4, truth)

if __name__ == "__main__": unittest.main()
