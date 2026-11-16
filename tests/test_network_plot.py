import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
TEST_TMP = ROOT / "tmp" / "test_network_plot"
TEST_TMP.mkdir(parents=True, exist_ok=True)

from network_plot import (load_node_labels, plot_similarity_network_grid,
                          select_top_edges, validate_affinity)


class NetworkPlotTests(unittest.TestCase):
    def test_top_edge_union_preserves_strongest_neighbors(self):
        ids = ["a", "b", "c", "d"]
        values = np.array([
            [1.0, 0.9, 0.2, 0.1],
            [0.9, 1.0, 0.8, 0.1],
            [0.2, 0.8, 1.0, 0.7],
            [0.1, 0.1, 0.7, 1.0],
        ])
        graph = pd.DataFrame(values, index=ids, columns=ids)
        edges = select_top_edges(graph, top_k=1)
        selected = {tuple(sorted((row.source, row.target)))
                    for row in edges.itertuples()}
        self.assertEqual(selected, {("a", "b"), ("b", "c"), ("c", "d")})

    def test_affinity_validation_rejects_isolated_sample(self):
        graph = pd.DataFrame([[1.0, 0.0], [0.0, 1.0]],
                             index=["a", "b"], columns=["a", "b"])
        with self.assertRaisesRegex(ValueError, "isolated"):
            validate_affinity(graph)

    def test_union_labels_can_be_restricted_to_a_modality(self):
        folder = TEST_TMP / "labels_case"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "predictions.csv"
        pd.DataFrame({
            "sample_id": ["a", "b", "c"],
            "cluster": [1, 2, 3],
        }).to_csv(path, index=False)
        labels = load_node_labels(path, ["c", "a"], "cluster")
        self.assertEqual(labels.index.tolist(), ["c", "a"])
        self.assertEqual(labels.tolist(), [3, 1])

    def test_four_panel_network_figure_uses_four_graphs(self):
        import json

        folder = TEST_TMP / "grid_case"
        folder.mkdir(parents=True, exist_ok=True)
        graph_paths = []
        label_paths = []
        for number, ids in enumerate((["a", "b", "c"], ["a", "c", "d"],
                                      ["b", "c", "d"], ["a", "b", "c", "d"]), 1):
            values = np.full((len(ids), len(ids)), 0.4)
            np.fill_diagonal(values, 1.0)
            graph_path = folder / f"graph{number}.csv"
            pd.DataFrame(values, index=ids, columns=ids).to_csv(graph_path)
            graph_paths.append(graph_path)
            label_path = folder / f"predictions{number}.csv"
            pd.DataFrame({
                "sample_id": ids,
                "cluster": [1 + (index % 2) for index in range(len(ids))],
            }).to_csv(label_path, index=False)
            label_paths.append(label_path)
        output_path = folder / "grid.png"
        metadata_path = folder / "metadata.json"
        plot_similarity_network_grid(
            graph_paths, output_path, ["A", "B", "C", "Final"],
            label_paths=label_paths, top_k=1, metadata_path=metadata_path,
        )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertTrue(output_path.is_file())
        self.assertEqual(len(metadata["panels"]), 4)
        self.assertEqual(metadata["panels"][-1]["nodes_total"], 4)
        self.assertEqual(metadata["label_source"], "one K-means label file per panel")


if __name__ == "__main__":
    unittest.main()
