import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import pandas as pd

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_cgga_lgg import EVENT, eligible_clinical
from run_formal_survival_comparison import COHORTS, METHODS, RATIOS, assemble, load_config


class FormalSurvivalTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "config/formal_survival_comparison.json").read_text())
        self.rows = [dict(cohort=cohort, overlap_ratio=ratio, method=method,
                          selected_k=self.config["selected_k"][cohort], global_logrank_p=.02)
                     for cohort in COHORTS for ratio in RATIOS for method in METHODS]

    def test_complete_table_preserves_all_results(self):
        long, wide = assemble(self.rows, self.config)
        self.assertEqual(len(long), 96)
        self.assertEqual(len(wide), 24)
        self.assertEqual(list(wide.cohort.drop_duplicates()), list(COHORTS))
        self.assertTrue(long.global_logrank_p.eq(.02).all())

    def test_duplicate_cannot_replace_a_missing_condition(self):
        rows = copy.deepcopy(self.rows)
        rows[-1] = rows[0]
        with self.assertRaises(ValueError):
            assemble(rows, self.config)

    def test_former_cohort_is_not_accepted_as_CGGA(self):
        config = copy.deepcopy(self.config)
        config["cohorts"][4] = "GBMLGG"
        with patch.object(Path, "read_text", return_value=json.dumps(config)):
            with self.assertRaises(ValueError):
                load_config(Path("protocol.json"))

    def test_clinical_inclusion_is_not_based_on_survival_significance(self):
        frame = pd.DataFrame({"Grade": ["WHO II", "WHO III", "WHO IV", "WHO II"],
                              "OS": [100, 250, 30, 80], EVENT: [0, 1, 1, 0],
                              "Age": [45, 50, 60, None], "Gender": ["F", "M", "M", "F"]},
                             index=["A", "B", "C", "D"])
        result = eligible_clinical({name: frame.copy() for name in ("mRNA", "Methylation", "miRNA")})
        self.assertEqual(list(result.index), ["A", "B"])
        swapped = frame.copy()
        swapped.loc[["A", "B"], EVENT] = [1, 0]
        result2 = eligible_clinical({name: swapped.copy() for name in ("mRNA", "Methylation", "miRNA")})
        self.assertEqual(list(result2.index), list(result.index))

    def test_nonpositive_p_values_are_rejected(self):
        self.rows[0]["global_logrank_p"] = 0
        with self.assertRaises(ValueError):
            assemble(self.rows, self.config)


if __name__ == "__main__":
    unittest.main()
