import sys
import types
import unittest
from unittest.mock import patch

from experiment import edge_homophily, load_dataset, stratified_splits, summarize, undirected_edges


class ExperimentHelpersTest(unittest.TestCase):
    def test_stratified_splits_are_disjoint_complete_and_matched(self):
        labels = [0] * 10 + [1] * 10
        splits = stratified_splits(labels, n_splits=3, seed=7)

        for split in splits:
            partitions = [set(split[name]) for name in ("train", "validation", "test")]
            self.assertFalse(partitions[0] & partitions[1])
            self.assertFalse(partitions[0] & partitions[2])
            self.assertFalse(partitions[1] & partitions[2])
            self.assertEqual(set.union(*partitions), set(range(len(labels))))
            self.assertEqual([len(split[name]) for name in ("train", "validation", "test")], [12, 4, 4])
            for name in ("train", "validation", "test"):
                self.assertEqual({labels[index] for index in split[name]}, {0, 1})

    def test_stratified_splits_reject_classes_too_small_to_partition(self):
        with self.assertRaisesRegex(ValueError, "at least three"):
            stratified_splits([0, 0, 1, 1, 1], n_splits=1)

    def test_undirected_edges_remove_loops_and_duplicates(self):
        self.assertEqual(
            undirected_edges([(0, 1), (1, 0), (2, 2), (1, 2)]),
            [(0, 1), (1, 2)],
        )

    def test_homophily_counts_unique_undirected_edges(self):
        self.assertEqual(edge_homophily([(0, 1), (1, 0), (1, 2), (2, 2)], [0, 0, 1]), 0.5)
        self.assertEqual(edge_homophily([(0, 0)], [0]), 0.0)

    def test_summary_reports_mean_and_population_standard_deviation(self):
        summary = summarize(
            {
                "model": [
                    {"test_accuracy": 0.4},
                    {"test_accuracy": 0.6},
                ]
            }
        )
        self.assertAlmostEqual(summary["model"]["mean_test_accuracy"], 0.5)
        self.assertAlmostEqual(summary["model"]["std_test_accuracy"], 0.1)

    def test_texas_uses_the_webkb_dataset(self):
        calls = []

        class FakeDataset:
            def __init__(self, root, name):
                calls.append((root, name))

            def __getitem__(self, index):
                return "graph"

        datasets = types.ModuleType("torch_geometric.datasets")
        datasets.Planetoid = FakeDataset
        datasets.WebKB = FakeDataset
        geometric = types.ModuleType("torch_geometric")
        geometric.datasets = datasets

        with patch.dict(
            sys.modules,
            {"torch_geometric": geometric, "torch_geometric.datasets": datasets},
        ):
            dataset, graph = load_dataset("Texas", "dataset-root")

        self.assertIsInstance(dataset, FakeDataset)
        self.assertEqual(graph, "graph")
        self.assertEqual(calls, [("dataset-root/WebKB", "Texas")])


if __name__ == "__main__":
    unittest.main()
