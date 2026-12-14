# Example of the optimized implementation of HyGMMSBM.
#
# Copyright (C) 2026 Kazuki Nakajima.
# Released under the GNU General Public License, version 3 (see the file LICENSE in this folder).

"""
Fit HyGMMSBM with the optimized implementation to a small synthetic hypergraph and evaluate
the prediction of held-out hyperedges by the AUC.

Usage: python example.py
"""

import math
import random

import hygmmsbm_optimized as hyg


def planted_hypergraph(n_nodes=60, n_communities=2, n_hyperedges=300, p_in=0.8, seed=0):
    """Hypergraph with planted communities. Each hyperedge (of size 2, 3, or 4) consists of nodes of
    one community with probability p_in and of nodes chosen uniformly at random otherwise."""
    rng = random.Random(seed)
    members = [[v for v in range(n_nodes) if v % n_communities == k] for k in range(n_communities)]
    hyperedges = set()
    while len(hyperedges) < n_hyperedges:
        s = rng.choice([2, 3, 4])
        pool = members[rng.randrange(n_communities)] if rng.random() < p_in else list(range(n_nodes))
        hyperedges.add(tuple(sorted(rng.sample(pool, s))))
    return sorted(hyperedges)


def auc(pos_scores, neg_scores):
    """AUC over positive-negative pairs: 1 if the positive node set has the higher score, 0.5 for a tie
    (relative difference of at most 1e-9), and 0 otherwise. Pairs with a NaN score are excluded."""
    total, n = 0.0, 0
    for a, b in zip(pos_scores, neg_scores):
        if a != a or b != b:
            continue
        n += 1
        if math.isclose(a, b):
            total += 0.5
        elif a > b:
            total += 1.0
    return total / n if n else float("nan")


def main():
    K = 2
    hyperedges = planted_hypergraph(n_communities=K)
    rng = random.Random(1)
    rng.shuffle(hyperedges)
    n_test = len(hyperedges) // 10
    test, train = hyperedges[:n_test], hyperedges[n_test:]

    # For each held-out hyperedge, a node set of the same size that is not a hyperedge
    nodes = sorted({v for e in hyperedges for v in e})
    all_hyperedges = set(hyperedges)
    negatives = []
    for e in test:
        while True:
            c = tuple(sorted(rng.sample(nodes, len(e))))
            if c not in all_hyperedges:
                break
        negatives.append(c)

    # Node sets that must not be sampled as non-hyperedges in the training data
    exclude = list(hyperedges) + negatives

    loglik, (theta, Q, n2id), info = hyg.fit(train, K, exclude=exclude, seed=0)
    print(f"Training data: {info['n_pos']} hyperedges and {info['n_neg']} non-hyperedges")
    print(f"Log-likelihood of the retained run: {loglik:.3f}")

    pos_scores = hyg.score_many(test, theta, Q, n2id)
    neg_scores = hyg.score_many(negatives, theta, Q, n2id)
    print(f"AUC for {len(test)} held-out hyperedges: {auc(pos_scores, neg_scores):.3f}")

    # Estimated memory for the tables with larger K and maximum hyperedge size S (the tables are not built)
    for K_large, S in [(10, 11), (14, 26)]:
        est = hyg.estimate_resources(K_large, S)
        print(f"K = {K_large}, S = {S}: estimated peak memory {est['GB_peak_est']:.3g} GB")


if __name__ == "__main__":
    main()
