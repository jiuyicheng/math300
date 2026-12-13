# When Does the Graph Help?

Graph Structure, Feature Quality, and Propagation in Node Classification

MATH 300 Final Project

**Authors:** Jiuyi (Joy) Cheng, Evelyn Shi, and Eika Zhou

## Project Overview

This project investigates when graph structure improves node classification beyond node features alone and why. It consists of baseline model comparisons, controlled feature corruption experiments, and spectral analysis of normalized graph propagation.

## Repository Structure

- `baseline.ipynb`: Data preprocessing, baseline model comparisons, hyperparameter tuning, and training dynamics.
- `feature_corruption.ipynb`: Gaussian feature corruption, robustness evaluation, and noise attenuation analysis.
- `requirements.txt`: Pinned Python dependencies.
- `figures/baseline/`: Class distributions, model accuracy comparisons, graph benefit, and training and validation loss curves.
- `figures/feature_corruption/`: Examples of corrupted features, model performance, robustness, graph benefit, training curves, and noise attenuation.
- `tables/baseline/`: Dataset statistics, class balance, split sizes, accuracy summaries, graph benefit, and selected checkpoints.
- `tables/feature_corruption/`: Dataset statistics, split sizes, accuracy summaries, robustness, homophily, graph benefit, and noise attenuation summaries.
- `logs/baseline/`:
  - `results.csv`: Individual model results, selected hyperparameters, checkpoints, and runtime.
  - `training_curves.csv`: Training and validation measurements at each epoch.
  - `tuning_log.csv`: Hyperparameter search results.
- `logs/feature_corruption/`:
  - `noise_results.csv`: Individual results across noise levels, models, and seeds.
  - `training_history.csv`: Training and validation measurements at each epoch.
  - `tuning_results.csv`: Hyperparameter search results using clean features.
  - `noise_attenuation.csv`: Individual signal and noise retention measurements.

## Dependencies and Computing Environment

The original experiments were run in Google Colab.

| Setting | Baseline | Feature Corruption |
|---|---|---|
| Python | 3.13 | 3.13 recommended |
| Device | Tesla T4 GPU | CPU |
| PyTorch | 2.14.1+cu130 | 2.14.1+cpu |

The remaining package versions are specified in `requirements.txt`.

Baseline runtimes are recorded in `logs/baseline/results.csv`. The cumulative runtime across the 180 runs, including hyperparameter tuning, is approximately 19.0 minutes. The feature corruption notebook also measures and prints the elapsed experimental runtime.

## Data Preparation

The following datasets are automatically downloaded through PyTorch Geometric 2.8.1:

| Dataset | PyG Source | Label Definition |
|---|---|---|
| Cora | Planetoid | Research topic |
| Texas | WebKB | Webpage category |
| Chameleon | WikipediaNetwork (Geom-GCN preprocessing) | Wikipedia traffic category |

Existing self-loops are removed, edges are symmetrized and deduplicated, and nonzero feature rows are normalized to unit L2 norm. GCN adds self-loops internally.

Both experiments use ten stratified random splits by class (seeds 0–9), with approximately 60% training, 20% validation, and 20% test nodes.

| Dataset | Training | Validation | Test |
|---|---:|---:|---:|
| Cora | 1,621 | 539 | 548 |
| Texas | 108 | 35 | 40 |
| Chameleon | 1,364 | 454 | 459 |

The class containing only one node in Texas is assigned to training only. All models share the same split generation procedure. Evaluation is transductive: features and edges are available throughout, but only training labels are used for fitting. Edge homophily is calculated using all node labels for descriptive analysis only.

## Experimental Configuration

### Baseline Comparison

Six models are compared: majority class prediction, logistic regression, MLP, label propagation, GCN, and GAT.

| Parameter | Setting |
|---|---|
| Neural architecture | Two layers, hidden dimension 64 |
| Activation | ReLU |
| Dropout | 0.5 |
| GAT attention | Eight hidden heads of dimension 8; one output head |
| Optimizer | Adam |
| Loss function | Cross-entropy |
| Maximum epochs | 200 |
| Early stopping patience | 30 |

Each tunable model receives nine hyperparameter configurations per dataset and split.

| Model | Hyperparameter Grid |
|---|---|
| Majority | No tunable hyperparameters |
| Logistic regression | C ∈ {10⁻³, 10⁻², ..., 10⁵} |
| MLP, GCN, GAT | Learning rate ∈ {0.001, 0.005, 0.01} × weight decay ∈ {0, 0.0005, 0.005} |
| Label propagation | α ∈ {0.5, 0.8, 0.9} × propagation steps ∈ {10, 20, 50} |

Within each neural network run, the checkpoint with the minimum validation loss is restored. Across configurations, the setting with the highest validation accuracy is selected. Test accuracy is evaluated after model selection.

The baseline experiment produces 180 individual results across models and splits, along with 1,350 hyperparameter tuning records.

### Feature Corruption

MLP and GCN use the same neural network settings and tuning grids as the baseline experiment.

Gaussian noise is added to normalized node features:

$$
X_r=X+r s_X E,\qquad
s_X=\frac{\|X\|_F}{\sqrt{NF}},\qquad
E_{if}\sim\mathcal{N}(0,1).
$$

- Noise levels: r ∈ {0, 0.25, 0.5, 1, 2}.
- Graph topology, labels, and matched splits remain fixed.
- Within each split, the same noise matrix is shared across models and rescaled across noise levels, using the random seed `seed + 1000`.
- Corrupted features are not renormalized.
- Hyperparameters are tuned using clean features only and held fixed across noise levels.
- Models are retrained at each positive noise level, with checkpoints selected by minimum validation loss.

The experiment produces 300 individual results across datasets, models, splits, and noise levels, along with 540 hyperparameter tuning records using clean features. Accuracy, macro-F1, graph benefit, accuracy degradation, and signal and noise retention are evaluated.

Both experiments report mean test accuracy and sample standard deviation across ten matched splits. Graph benefit is computed within each split before averaging.

## Reproducing the Results

Clone the repository:

```bash
git clone https://github.com/jiuyicheng/math300.git
cd math300
```

Install the pinned dependencies in a Python 3.13 environment:

```bash
python -m pip install -r requirements.txt
```

Open the notebooks in Google Colab, Jupyter, or VS Code using an environment with the required dependencies installed.

1. Run `baseline.ipynb` from top to bottom to reproduce the baseline comparisons.
2. Run `feature_corruption.ipynb` from top to bottom with `PILOT_MODE = False` to reproduce the feature corruption experiments.

Datasets are downloaded automatically. The baseline notebook saves experimental logs to `minloss_experiment/`. The feature corruption notebook saves logs to `results/rq2_val_loss_final/` and figures to `figures/rq2_val_loss_final/`.

The feature corruption notebook supports resuming experiments from existing logs. Use a fresh output directory for an independent rerun.

Exact numerical results and runtime may vary across computing devices.

## Experiment Record

| Experiment | Motivation | Observation and Subsequent Analysis |
|---|---|---|
| Baseline comparison | Test whether graph structure improves classification | GCN improves accuracy on Cora and Chameleon but reduces it on Texas, motivating a closer examination of feature quality. |
| GAT comparison | Test whether learned attention improves on aggregation based on node degrees | GAT and GCN achieve comparable accuracy, providing no consistent advantage for learned attention. |
| Feature corruption | Isolate the effect of feature quality while holding graph topology fixed | GCN is more robust on Cora and Chameleon but remains less accurate than MLP on Texas. |
| Noise attenuation | Examine whether normalized propagation explains robustness | Propagation attenuates both noise and clean features, motivating spectral analysis of the trade-off between denoising and information preservation. |

Detailed mathematical reasoning, experimental results, uncertainty, limitations, and conclusions are provided in the final report.