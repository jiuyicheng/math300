import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def stratified_splits(labels, n_splits=10, seed=42, train_fraction=0.6, val_fraction=0.2):
    if train_fraction <= 0 or val_fraction <= 0 or train_fraction + val_fraction >= 1:
        raise ValueError("train_fraction and val_fraction must be positive and sum to less than one")

    groups = defaultdict(list)
    for index, label in enumerate(labels):
        groups[label].append(index)

    splits = []
    for split_number in range(n_splits):
        rng = random.Random(seed + split_number)
        train_indices, val_indices, test_indices = [], [], []
        for indices in groups.values():
            if len(indices) < 3:
                raise ValueError("each class needs at least three nodes for stratified splits")
            shuffled = indices[:]
            rng.shuffle(shuffled)
            test_count = max(1, round(len(shuffled) * (1 - train_fraction - val_fraction)))
            val_count = max(1, round(len(shuffled) * val_fraction))
            if test_count + val_count >= len(shuffled):
                raise ValueError("split fractions leave no training nodes in at least one class")
            test_indices.extend(shuffled[:test_count])
            val_indices.extend(shuffled[test_count : test_count + val_count])
            train_indices.extend(shuffled[test_count + val_count :])

        splits.append(
            {
                "train": sorted(train_indices),
                "validation": sorted(val_indices),
                "test": sorted(test_indices),
            }
        )
    return splits


def undirected_edges(edges):
    return sorted(
        {
            (min(int(source), int(target)), max(int(source), int(target)))
            for source, target in edges
            if int(source) != int(target)
        }
    )


def edge_homophily(edges, labels):
    edges = undirected_edges(edges)
    if not edges:
        return 0.0
    return sum(labels[source] == labels[target] for source, target in edges) / len(edges)


def accuracy(predictions, labels, indices):
    return sum(predictions[index] == labels[index] for index in indices) / len(indices)


def summarize(results):
    return {
        model: {
            "mean_test_accuracy": statistics.mean(scores),
            "std_test_accuracy": statistics.pstdev(scores),
        }
        for model, scores in (
            (name, [split["test_accuracy"] for split in model_results])
            for name, model_results in results.items()
        )
    }


def load_dataset(name, root):
    from torch_geometric.datasets import Planetoid, WebKB

    if name == "Cora":
        dataset = Planetoid(root=str(Path(root) / "Planetoid"), name="Cora")
    elif name == "Texas":
        dataset = WebKB(root=str(Path(root) / "WebKB"), name="Texas")
    else:
        raise ValueError(f"unsupported dataset: {name}")
    return dataset, dataset[0]


def normalized_adjacency(edge_index, num_nodes, torch):
    edges = undirected_edges(zip(edge_index[0].tolist(), edge_index[1].tolist()))
    row, col = [], []
    for source, target in edges:
        row.extend((source, target))
        col.extend((target, source))
    row.extend(range(num_nodes))
    col.extend(range(num_nodes))

    indices = torch.tensor([row, col], dtype=torch.long)
    values = torch.ones(len(row), dtype=torch.float32)
    adjacency = torch.sparse_coo_tensor(indices, values, (num_nodes, num_nodes)).coalesce()
    degree = torch.sparse.sum(adjacency, dim=1).to_dense()
    inverse_sqrt_degree = degree.pow(-0.5)
    normalized_values = (
        adjacency.values()
        * inverse_sqrt_degree[adjacency.indices()[0]]
        * inverse_sqrt_degree[adjacency.indices()[1]]
    )
    return torch.sparse_coo_tensor(
        adjacency.indices(), normalized_values, adjacency.shape
    ).coalesce()


def train_neural_model(features, labels, adjacency, split, model_type, seed, epochs, patience):
    import copy
    import torch
    from torch import nn
    from torch.nn import functional as functional

    class NodeClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Linear(features.shape[1], 64)
            self.second = nn.Linear(64, int(labels.max().item()) + 1)

        def forward(self, node_features):
            if model_type == "gcn":
                hidden = torch.sparse.mm(adjacency, node_features)
                hidden = self.first(hidden)
                hidden = functional.relu(hidden)
                hidden = functional.dropout(hidden, p=0.5, training=self.training)
                hidden = torch.sparse.mm(adjacency, hidden)
            else:
                hidden = self.first(node_features)
                hidden = functional.relu(hidden)
                hidden = functional.dropout(hidden, p=0.5, training=self.training)
            return self.second(hidden)

    torch.manual_seed(seed)
    model = NodeClassifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    train_indices = torch.tensor(split["train"], dtype=torch.long)
    validation_indices = split["validation"]
    best_accuracy = -1.0
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(features)
        loss = functional.cross_entropy(logits[train_indices], labels[train_indices])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_accuracy = accuracy(
                model(features).argmax(dim=1).tolist(),
                labels.tolist(),
                validation_indices,
            )
        history.append({"epoch": epoch + 1, "train_loss": float(loss.item()), "validation_accuracy": validation_accuracy})
        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        predictions = model(features).argmax(dim=1).tolist()
    return predictions, history, best_epoch


def label_propagation(adjacency, labels, train_indices, num_classes, iterations=100, alpha=0.9):
    import torch

    training_labels = torch.zeros((len(labels), num_classes), dtype=torch.float32)
    indices = torch.tensor(train_indices, dtype=torch.long)
    training_labels[indices, labels[indices]] = 1.0
    values = training_labels.clone()
    for _ in range(iterations):
        values = alpha * torch.sparse.mm(adjacency, values) + (1 - alpha) * training_labels
        values[indices] = training_labels[indices]
    return values.argmax(dim=1).tolist()


def run_dataset(name, root, output, n_splits, epochs, patience):
    import numpy as np
    import torch
    import sklearn
    import torch_geometric
    from sklearn.linear_model import LogisticRegression

    dataset, data = load_dataset(name, root)
    features = data.x.float().cpu()
    labels = data.y.long().cpu()
    label_values = labels.tolist()
    edges = list(zip(data.edge_index[0].tolist(), data.edge_index[1].tolist()))
    unique_edges = undirected_edges(edges)
    adjacency = normalized_adjacency(data.edge_index, len(labels), torch)
    splits = stratified_splits(label_values, n_splits=n_splits)
    model_names = ("majority", "logistic_regression", "mlp", "gcn", "label_propagation")
    results = {model: [] for model in model_names}
    split_results = []

    for split_number, split in enumerate(splits):
        train_indices = split["train"]
        validation_indices = split["validation"]
        test_indices = split["test"]
        majority_label = Counter(label_values[index] for index in train_indices).most_common(1)[0][0]
        baseline_predictions = [majority_label] * len(labels)
        predictions = {
            "majority": (baseline_predictions, [], None),
        }

        classifier = LogisticRegression(C=1.0, max_iter=1000, random_state=42 + split_number)
        classifier.fit(features[train_indices].numpy(), labels[train_indices].numpy())
        logistic_predictions = classifier.predict(features.numpy()).tolist()
        predictions["logistic_regression"] = (logistic_predictions, [], None)

        for model_type in ("mlp", "gcn"):
            model_predictions, history, best_epoch = train_neural_model(
                features,
                labels,
                adjacency,
                split,
                model_type,
                seed=42 + split_number,
                epochs=epochs,
                patience=patience,
            )
            predictions[model_type] = (model_predictions, history, best_epoch)

        propagated = label_propagation(adjacency, labels, train_indices, int(labels.max().item()) + 1)
        predictions["label_propagation"] = (propagated, [], None)

        model_results = {}
        for model_name, (model_predictions, history, best_epoch) in predictions.items():
            validation_accuracy = accuracy(model_predictions, label_values, validation_indices)
            test_accuracy = accuracy(model_predictions, label_values, test_indices)
            result = {
                "validation_accuracy": validation_accuracy,
                "test_accuracy": test_accuracy,
                "best_epoch": best_epoch,
                "training_curve": history,
            }
            results[model_name].append(result)
            model_results[model_name] = result
        split_results.append(
            {
                "split": split_number + 1,
                "sizes": {partition: len(indices) for partition, indices in split.items()},
                "class_counts": {
                    partition: {
                        str(label): count
                        for label, count in sorted(
                            Counter(label_values[index] for index in indices).items()
                        )
                    }
                    for partition, indices in split.items()
                },
                "models": model_results,
            }
        )

    class_counts = {str(label): count for label, count in sorted(Counter(label_values).items())}
    report = {
        "dataset": name,
        "dataset_version": {
            "torch": torch.__version__,
            "torch_geometric": torch_geometric.__version__,
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
        },
        "label_definitions": {
            "class_categories": {
                "Cora": [
                    "Case_Based",
                    "Genetic_Algorithms",
                    "Neural_Networks",
                    "Probabilistic_Methods",
                    "Reinforcement_Learning",
                    "Rule_Learning",
                    "Theory",
                ],
                "Texas": ["student", "project", "course", "staff", "faculty"],
            }[name],
            "class_ids": "Integer labels are supplied by the PyTorch Geometric dataset.",
        },
        "graph": {
            "num_nodes": len(labels),
            "num_unique_undirected_non_self_edges": len(unique_edges),
            "edge_preprocessing": "Symmetrize; deduplicate; discard input self-loops; add one self-loop per node for normalized adjacency.",
            "full_label_edge_homophily": edge_homophily(unique_edges, label_values),
        },
        "class_counts": class_counts,
        "split_definition": "Matched stratified 60/20/20 train/validation/test splits; fixed seed 42.",
        "summary": summarize(results),
        "splits": split_results,
    }
    output_path = Path(output) / f"{name.lower()}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{name}: wrote {output_path}")
    for model_name, summary in report["summary"].items():
        print(
            f"  {model_name}: {summary['mean_test_accuracy']:.4f} "
            f"+/- {summary['std_test_accuracy']:.4f}"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Compare feature-only and graph-based node classifiers.")
    parser.add_argument("--datasets", nargs="+", choices=("Cora", "Texas"), default=("Cora", "Texas"))
    parser.add_argument("--root", default="data", help="Directory for PyTorch Geometric datasets.")
    parser.add_argument("--output", default="results", help="Directory for JSON reports.")
    parser.add_argument("--splits", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.splits < 1 or args.epochs < 1 or args.patience < 1:
        raise SystemExit("--splits, --epochs, and --patience must be positive")
    for name in args.datasets:
        run_dataset(name, args.root, args.output, args.splits, args.epochs, args.patience)


if __name__ == "__main__":
    main()
