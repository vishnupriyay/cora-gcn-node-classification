# Graph Convolutional Network for Semi-Supervised Node Classification

## Overview

This project implements and evaluates a Graph Convolutional Network (GCN) for semi-supervised node classification using the **Cora citation network**.

The primary objective is to investigate whether incorporating graph structure through neighbourhood-based feature aggregation improves node classification performance compared with a conventional feature-only neural network.

A two-layer GCN is implemented using PyTorch and PyTorch Geometric. Its performance is compared against a Multi-Layer Perceptron (MLP) baseline trained using node features alone.

## Dataset

The experiments use the Cora citation network, a benchmark dataset for graph-based machine learning.

| Property | Value |
|---|---:|
| Nodes | 2,708 |
| Edges | 10,556 |
| Node features | 1,433 |
| Classes | 7 |
| Training nodes | 140 |
| Validation nodes | 500 |
| Test nodes | 1,000 |

Each node represents a scientific publication, node features represent document attributes, and edges represent citation relationships.

The task is to classify each publication into one of seven research categories.

## Methodology

### 1. Graph Convolutional Network

A two-layer GCN was implemented to learn node representations by combining node features with information aggregated from neighbouring nodes.

The graph convolution operation follows:

\[
H^{(l+1)} =
\sigma\left(
\hat D^{-1/2}\hat A\hat D^{-1/2}
H^{(l)}W^{(l)}
\right)
\]

where:

- \(\hat A\) is the adjacency matrix with self-loops.
- \(\hat D\) is the corresponding degree matrix.
- \(H^{(l)}\) represents node features or learned representations at layer \(l\).
- \(W^{(l)}\) is a trainable weight matrix.
- \(\sigma\) is a nonlinear activation function.

### 2. MLP Baseline

A feature-only Multi-Layer Perceptron was implemented as a baseline.

Unlike the GCN, the MLP uses node features without incorporating citation-network connectivity.

This comparison helps examine the contribution of graph structure to classification performance.

### 3. Training and Evaluation

- Used the standard Cora training, validation, and test splits.
- Used validation accuracy for model selection and early stopping.
- Evaluated final performance on the held-out test set.
- Compared models using accuracy and macro-averaged F1-score.

## Results

| Model | Test Accuracy | Macro-F1 |
|---|---:|---:|
| GCN | **79.90%** | **0.7893** |
| MLP baseline | 56.90% | 0.5578 |

The GCN achieved a 23.00 percentage-point improvement in test accuracy over the feature-only MLP baseline.

The results indicate that incorporating citation-network structure through neighbourhood-based feature aggregation improved classification performance in this experiment.

## Technologies Used

- Python
- PyTorch
- PyTorch Geometric
- NumPy
- scikit-learn
- Google Colab

## Repository Structure

```text
cora-gcn-node-classification/
│
├── Cora_GCN_Implementation.ipynb
├── README.md
└── requirements.txt
```

## Scope and Limitations

- This is an independent implementation and comparative evaluation on a benchmark dataset.
- The experiment focuses on a two-layer GCN and a feature-only MLP baseline.
- Results are specific to the Cora dataset and the evaluated data split.
- The experiment does not establish that GCNs outperform other approaches across all graph datasets.

## References

Kipf, T. N., & Welling, M. (2017). *Semi-Supervised Classification with Graph Convolutional Networks.*

https://arxiv.org/abs/1609.02907

Dataset: Cora citation network, available through PyTorch Geometric.
