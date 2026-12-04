# MATH 300: When does a graph improve node prediction?

This project compares whether graph structure improves node classification over
node features alone. The default experiment uses Cora (homophilic citation
network) and Texas (the WebKB webpage graph, where connected pages can have
different labels). Both are available from PyTorch Geometric.

## Reproducible experiment

Use Python 3.10+ and install the pinned dependencies:

```bash
python -m pip install -r requirements.txt
python experiment.py --root data --output results
```

The default run uses ten matched random splits per dataset. For every split,
all methods use the same stratified 60/20/20 train/validation/test node indices.
Splits are generated with a fixed seed; each class must have at least three
nodes. Features and the complete graph are visible to every method, but model
training and label propagation use training labels only. Validation labels
select the best training epoch; test labels are evaluated only after model
selection. No edge preprocessing uses labels.

The comparison includes:

* Majority-class prediction.
* Logistic regression on node features.
* A two-layer MLP on node features.
* A two-layer GCN using symmetrically normalized adjacency.
* Iterative label propagation initialized only with training labels.

The MLP and GCN use the same fixed hidden width, optimizer, epoch limit, and
validation-based early-stopping budget; neither receives a hyperparameter
search unavailable to the other. Label propagation uses a fixed propagation
coefficient. The output JSON records per-split validation and test accuracy,
training loss and validation-accuracy curves, split sizes, class counts, and
mean/population-standard-deviation test accuracy across splits.

`results/<dataset>.json` records the dataset name and the installed
PyTorch/PyTorch Geometric versions, which identify the dataset loader version.
The loader uses the dataset-provided node features and integer class labels.
The JSON records the label categories: Cora's seven paper subject classes and
Texas's five WebKB webpage categories (student, project, course, staff, and
faculty); integer labels are supplied by the dataset loader.
Edges are made undirected, duplicate edges and input self-loops are removed,
and one self-loop per node is added when constructing the GCN's normalized
adjacency. The reported homophily fraction counts each unique undirected
non-self edge once and is calculated from all labels only as a final
descriptive statistic; it is not used for training or model selection.

Use `--datasets Cora` or `--datasets Texas` to run a single dataset.
`--splits`, `--epochs`, `--patience`, `--root`, and `--output` can be adjusted
for shorter exploratory runs. Keep dataset choice, split count, and model
settings fixed when comparing results. Differences across these two datasets
are suggestive rather than causal: graph structure, features, class balance,
and dataset size all differ.

## Mathematical connection: repeated linear propagation

Let an undirected graph have adjacency matrix \(A\), add self-loops, and let
\(\tilde D_{ii}=\sum_j(A+I)_{ij}\). Its symmetrically normalized adjacency is
\(S=\tilde D^{-1/2}(A+I)\tilde D^{-1/2}\). For a connected graph, \(S\) is
symmetric and nonnegative, has eigenvalue \(1\) with unit eigenvector
\(u=\sqrt{\tilde d}/\|\sqrt{\tilde d}\|_2\), and all other eigenvalues have
magnitude less than one. Thus, for any node signal \(x\),

\[
S^k x = uu^\mathsf{T}x + r_k,\qquad
\|r_k\|_2 \le |\lambda_2|^k\|x-uu^\mathsf{T}x\|_2,
\]

where \(|\lambda_2|\) is the largest magnitude of a nontrivial eigenvalue.
Repeated propagation therefore converges to a signal proportional to the
square root of node degree. For a disconnected graph, there is one such
stationary direction per connected component, and each component's signal
converges to its projection onto that component's normalized square-root
degree vector.

This is an analysis of repeatedly applying a fixed linear operator, not an
exact description of a trained nonlinear GCN: a GCN has learned weights,
nonlinear activations, finite depth, and a supervised training objective.
Increasing depth can still make node representations more alike, but its
effect on prediction depends on those learned transformations and data.

## Tests

Run the dependency-free helper tests with:

```bash
python -m unittest discover -s tests
```
