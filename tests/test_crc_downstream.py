import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crc_downstream import collapse_mrna_to_symbols, selected_classifier


class CRCDownstreamTests(unittest.TestCase):
    def test_gene_symbols_are_extracted_and_duplicate_symbols_are_averaged(self):
        frame = pd.DataFrame(
            [[1.0, 3.0, 5.0], [2.0, 4.0, 8.0]],
            index=["S1", "S2"], columns=["A|1", "A|2", "B|3"],
        )
        result = collapse_mrna_to_symbols(frame)
        self.assertEqual(list(result.columns), ["A", "B"])
        self.assertEqual(result.loc["S1", "A"], 2.0)

    def test_external_selection_is_explicit(self):
        metrics = pd.DataFrame([
            {"combination": "mRNA", "classifier": "RF", "accuracy": 0.7,
             "macro_f1": 0.6, "weighted_f1": 0.65}
        ])
        config = {
            "classifiers": {"models": ["RF"]},
            "external_validation": {"selected_classifier": None},
        }
        name, row = selected_classifier(config, metrics)
        self.assertIsNone(name)
        self.assertIsNone(row)
        config["external_validation"]["selected_classifier"] = "RF"
        name, row = selected_classifier(config, metrics)
        self.assertEqual(name, "RF")
        self.assertEqual(row["combination"], "mRNA")


if __name__ == "__main__":
    unittest.main()
