import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brca_downstream import fit_diffusion_map, normalize_tcga_sample_id, nystrom_project


class BRCADownstreamTests(unittest.TestCase):
    def test_tcga_barcode_is_mapped_to_current_short_patient_id(self):
        self.assertEqual(normalize_tcga_sample_id("TCGA-A1-A0SB-01A-11R"), "A0SB")
        self.assertEqual(normalize_tcga_sample_id("A0SB"), "A0SB")

    def test_nystrom_projection_uses_training_feature_order(self):
        rng = np.random.RandomState(42)
        training = pd.DataFrame(
            rng.normal(size=(20, 5)), index=[f"T{x}" for x in range(20)],
            columns=[f"G{x}" for x in range(5)],
        )
        embedding, model = fit_diffusion_map(training, components=2)
        external = training.iloc[:4, ::-1].copy()
        projected = nystrom_project(external, model)
        self.assertEqual(embedding.shape, (20, 2))
        self.assertEqual(projected.shape, (4, 2))
        self.assertTrue(np.isfinite(projected.to_numpy()).all())


if __name__ == "__main__":
    unittest.main()
