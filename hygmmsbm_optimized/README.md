# Optimized implementation of HyGMMSBM

This folder contains our optimized implementation of the inference algorithm of HyGMMSBM, the hypergraph mixed-membership stochastic block model proposed in

> M. Sales-Pardo, A. Mariné-Tena, and R. Guimerà, "Hyperedge prediction and the statistical mechanisms of higher-order and lower-order interactions in complex networks," *Proceedings of the National Academy of Sciences* **120**, e2303887120 (2023).

The implementation is a modified version of the original code of HyGMMSBM (`mmsbm.py` in [seeslab/HyGMMSBM](https://github.com/seeslab/HyGMMSBM), commit `9dd48db`).
We developed it to compare HyGMMSBM with HyperMOSBM (see the [README of this repository](../README.md)).

## What is changed

In HyGMMSBM, the probability that a set of *s* nodes forms a hyperedge is a sum over all assignments of the *s* nodes to the *K* communities.
The original code evaluates this sum by enumerating all *K*<sup>*s*</sup> ordered assignments for every training example (hyperedge or non-hyperedge) in each EM iteration, and likewise when computing the log-likelihood and the prediction scores.
It also stores arrays with at least *K*<sup>*S*</sup> rows, where *S* is the maximum hyperedge size in the training data.

Because the affinity parameter depends only on the multiset of communities to which the nodes are assigned, the *K*<sup>*s*</sup> ordered assignments fall into C(*K*+*s*−1, *s*) multisets, each sharing a single affinity parameter.
Our implementation exploits this symmetry:

- For each training example, it computes the sum of the products of membership values over the assignments in each multiset by dynamic programming, adding the nodes one at a time.
- It obtains the updates of the membership values by traversing this computation backward, and those of the affinity parameters with one product of *s* membership values per multiset, as in the original code.
- It stores arrays with one row per multiset instead of one per ordered assignment.

This reduces the number of arithmetic operations per training example of size *s* from order *sK*<sup>*s*</sup> to order *s* C(*K*+*s*−1, *s*).
The implementation computes the same quantities as the original code and therefore performs the same EM updates, starting from the same initial parameter values (drawn with the same sequence of random numbers) on the same training data; only the order of floating-point operations differs.
Like the original code, it is written in Python and uses Numba for just-in-time compilation.

The computation time and memory required still grow with the number of affinity parameters, C(*K*+*s*−1, *s*) for hyperedges of size *s*.
The functions `estimate_resources` and `estimate_from_lines` estimate the memory required without building the tables.

## Settings used in our comparison

The default arguments of `fit` are the settings that we used:

- 500 EM iterations for each initialization, without a convergence criterion (`n_iter=500`).
- 10 random initializations; the fit with the highest log-likelihood of the training data after the last iteration is retained (`n_runs=10`).
- Training data: the training hyperedges, together with non-hyperedges. For each hyperedge size, nine non-hyperedges per training hyperedge of that size (`neg_per_pos=9`), or all available candidates if fewer, are sampled uniformly at random from the nodes in the training hyperedges, excluding all hyperedges in the data and all node sets used for evaluation (`exclude`).

We set the number of communities *K* to the number of categories in the node metadata.
The score of a candidate hyperedge is the probability that it is a hyperedge (`score` and `score_many`); nodes absent from the training hyperedges are given the mean membership vector of the nodes in the training hyperedges.
This probability is zero for sizes absent from the training data and is undefined (NaN) for sizes larger than the largest size in the training data.

## Requirements

Python 3, NumPy, and Numba.
We ran the code with Python 3.13.12, NumPy 2.4.6, and Numba 0.66.0.

## Usage

Run the code in this folder (or add this folder to the Python path).

```python
import hygmmsbm_optimized as hyg

# train_hyperedges: list of hyperedges, each a tuple of integer node ids
# exclude: node sets that must not be sampled as non-hyperedges
#          (all hyperedges in the data and all node sets used for evaluation)
loglik, (theta, Q, n2id), info = hyg.fit(train_hyperedges, K, exclude=exclude, seed=0)

# probability that each candidate node set is a hyperedge
scores = hyg.score_many(candidates, theta, Q, n2id)
```

`example.py` fits the model to a small synthetic hypergraph and computes the AUC for held-out hyperedges:

```
python example.py
```

## License

The code in this folder is a modified version of the original code of HyGMMSBM, which is licensed under the GNU General Public License v3.0.
It is therefore released under the same license (see `LICENSE`).
The rest of this repository is released under the MIT License.
