# Optimized implementation of the inference algorithm of HyGMMSBM.
#
# This file is a modified version of the original code of HyGMMSBM
# (mmsbm.py in https://github.com/seeslab/HyGMMSBM, commit 9dd48db)
# by M. Sales-Pardo, A. Mariné-Tena, and R. Guimerà, which is licensed under
# the GNU General Public License, version 3.
# Modifications copyright (C) 2026 Kazuki Nakajima.
#
# This program is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License, version 3, as published
# by the Free Software Foundation.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
# FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for
# more details.
#
# You should have received a copy of the GNU General Public License along
# with this program (see the file LICENSE in this folder). If not, see
# <https://www.gnu.org/licenses/>.

"""
Optimized implementation of the inference algorithm of HyGMMSBM.

HyGMMSBM is the hypergraph mixed-membership stochastic block model proposed in
M. Sales-Pardo, A. Mariné-Tena, and R. Guimerà, "Hyperedge prediction and the
statistical mechanisms of higher-order and lower-order interactions in complex
networks", Proc. Natl. Acad. Sci. USA 120, e2303887120 (2023).

The model, the EM algorithm, and the initialization are the same as in the
original code; only the way in which the quantities in each EM iteration are
computed differs. As specified by the authors of HyGMMSBM, the training data
consist of hyperedges (label 1) and non-hyperedges (label 0).

Notation
--------
K is the number of communities. An observation e of size s is a line of the
training data, i.e., a hyperedge (label v = 1) or a non-hyperedge (label
v = 0), with nodes n_1, ..., n_s in the order in which they appear in the line.
A "class" is a multiset of s communities. The classes of size s are numbered in
the lexicographic order of their non-decreasing tuples, i.e., in the order of
itertools.combinations_with_replacement(range(K), s); this is also the order in
which the original code draws their initial values. All multisets of sizes
0, ..., maxS are numbered consecutively, by size and, within each size, in
this order. off[j] is the number of the first multiset of size j, and
M[j] = C(K + j - 1, j) is the number of multisets of size j.

Computation of an EM iteration
------------------------------
Let w_e[t] = q[c(t)][v] * prod_i theta[n_i][t_i], where t runs over the K^s
ordered assignments of the nodes of e to the communities and c(t) is the class
of t. The original code computes p_e = sum_t w_e[t] and the updates of the
parameters by enumerating all K^s ordered assignments. This module computes the
same quantities as follows.

(1) p_e. A forward pass of dynamic programming multiplies the polynomials
    sum_k theta[n_i][k] x_k one node at a time and gives, for each class c,
    the coefficient coef_c = sum_{t in c} prod_i theta[n_i][t_i]. Then
    p_e = sum_c q[c][v] * coef_c. The table add[m, k] gives the number of the
    multiset obtained by adding community k to multiset m.
(2) theta. A backward pass gives, for each position j in e and each community
    k, g_j[k] = sum_{t: t_j = k} w_e[t], which is the contribution that the
    original code accumulates for the node at position j. Nodes that appear
    more than once in a line are treated as in the original code.
(3) q. As in the original code, the accumulator of class c is updated with the
    term of one ordered assignment, rep_c, which lists the communities of c in
    non-increasing order and assigns them to n_1, ..., n_s:
    A_c[v] += q[c][v] * prod_i theta[n_i][rep_c[i]] / p_e.
    The product is computed in the same order as in the original code.
(4) Normalization, as in the original code:
    q[c][v] = A_c[v] / (A_c[0] + A_c[1] + 1e-10) for the classes of sizes
    2, ..., maxS, and theta[i] is divided by the number of times node i
    appears in the training data (lines of size one included).

Affinity parameters
-------------------
Q is a list of length maxS + 1. Q[s] is a float64 array of shape
(C(K + s - 1, s), 2), whose rows are the classes of size s in the order above.
Q[s][c][1] is the parameter used for prediction. Q[0] and Q[1] are zero, as in
the original code.

Floating-point arithmetic
-------------------------
The order of the floating-point operations in p_e and in the update of theta
differs from that in the original code, and the results agree with those of the
original code up to rounding errors. The initial values of theta and Q are
computed with the same operations as in the original code and are identical.
As in the original code, a division by zero raises ZeroDivisionError, and
log(0) gives -inf.
"""

from __future__ import annotations

import itertools
import math
import random

import numpy as np
from numba import njit

__all__ = [
    "build_training_lines", "read_lines", "init_params", "iterate", "loglik", "fit",
    "score", "score_many", "class_list", "estimate_resources", "estimate_from_lines",
]


# ---------------------------------------------------------------------------------------------
# Training data
# ---------------------------------------------------------------------------------------------

def _key(e):
    """Node set as a sorted tuple of integers."""
    return tuple(sorted(int(v) for v in e))


def build_training_lines(train_hyperedges, exclude=(), neg_per_pos=9, seed=0, enum_limit=3_000_000):
    """Training data in the format of the original code ('a_b_c label').

    The training data consist of the training hyperedges (label 1) and
    non-hyperedges (label 0). For each hyperedge size s, the target number of
    non-hyperedges is neg_per_pos times the number of training hyperedges of
    size s. The non-hyperedges are sampled uniformly at random from the node
    sets of size s that consist of nodes in the training hyperedges and are
    neither training hyperedges nor in `exclude`. If there are fewer such node
    sets than the target number, all of them are used. The candidates are
    enumerated only if their number, C(n, s), is at most enum_limit;
    otherwise, they are sampled by rejection.

    Parameters
    ----------
    train_hyperedges : iterable of iterables of int
        Training hyperedges.
    exclude : iterable of iterables of int
        Node sets that must not be used as non-hyperedges, e.g., all hyperedges
        in the data and all node sets used for evaluation.
    neg_per_pos : int
        Number of non-hyperedges per training hyperedge of the same size.
    seed : int
        Seed of the random number generator used here (random.Random(seed)).

    Returns
    -------
    lines : list of str
        Lines 'a_b_c label' in random order.
    n_pos, n_neg : int
        Numbers of hyperedges and non-hyperedges in the training data.
    capped : dict
        {s: (number of candidates, target number)} for the sizes s for which
        all candidates are used.
    """
    exclude_keys = {_key(e) for e in exclude}
    rng = random.Random(seed)
    pos = [_key(e) for e in train_hyperedges]
    pos_set = set(pos)
    nodes = sorted({v for e in pos for v in e})
    lines = ["_".join(map(str, e)) + " 1" for e in pos]
    by_size = {}
    for e in pos:
        by_size[len(e)] = by_size.get(len(e), 0) + 1
    n_neg_total, capped = 0, {}
    for s_, n_pos_s in sorted(by_size.items()):
        target = neg_per_pos * n_pos_s
        n_cand = math.comb(len(nodes), s_)
        if n_cand <= enum_limit:
            pool = [c for c in itertools.combinations(nodes, s_) if c not in pos_set and c not in exclude_keys]
            if len(pool) <= target:
                chosen = pool; capped[s_] = (len(pool), target)
            else:
                chosen = rng.sample(pool, target)
        else:
            chosen, seen = [], set()
            while len(chosen) < target:
                c = tuple(sorted(rng.sample(nodes, s_)))
                if c in pos_set or c in exclude_keys or c in seen:
                    continue
                seen.add(c); chosen.append(c)
        lines += ["_".join(map(str, c)) + " 0" for c in chosen]
        n_neg_total += len(chosen)
    rng.shuffle(lines)
    return lines, len(pos), n_neg_total, capped


# ---------------------------------------------------------------------------------------------
# Enumeration of multisets and tables
# ---------------------------------------------------------------------------------------------

def _multiset_counts(K, maxS):
    """M[j] = C(K+j-1, j) (the number of multisets of size j) and off[j], the number of the first
    multiset of size j (length maxS+2). Computed exactly with Python integers."""
    if K < 1:
        raise ValueError("K must be at least 1")
    if maxS < 0:
        raise ValueError("maxS must be at least 0")
    M = [math.comb(K + j - 1, j) for j in range(maxS + 1)]
    off = [0]
    for j in range(maxS + 1):
        off.append(off[-1] + M[j])
    return M, off


def _cum_table(K, maxS):
    """Cumulative table used to rank multisets: cum[r, y] = sum_{x<y} cnt[r, x] (int64, shape (maxS+1, K+1)).
    cnt[r, x] is the number of non-decreasing sequences of length r with values in x..K-1, i.e.,
    C(K-x+r-1, r) (for x = K, 1 if r = 0 and 0 otherwise). The lexicographic rank of a non-decreasing
    sequence b of length n is sum_i (cum[n-1-i, b_i] - cum[n-1-i, b_{i-1}]), with b_{-1} = 0."""
    cnt = [[0] * (K + 1) for _ in range(maxS + 1)]
    for r in range(maxS + 1):
        for x in range(K + 1):
            if x < K:
                cnt[r][x] = math.comb(K - x + r - 1, r)
            else:
                cnt[r][x] = 1 if r == 0 else 0
    cum = np.zeros((maxS + 1, K + 1), dtype=np.int64)
    for r in range(maxS + 1):
        acc = 0
        for y in range(K + 1):
            if acc > np.iinfo(np.int64).max:
                raise OverflowError("the number of multisets exceeds the range of int64")
            cum[r, y] = acc
            if y < K:
                acc += cnt[r][y]
    return cum


@njit(cache=False)
def _build_tables_nb(K, maxS, off, cum):
    """add[g, k]: the number of the multiset obtained by adding community k to multiset g (of size < maxS).
    minel[g]: the smallest element of multiset g (K-1 for the empty multiset g = 0)."""
    nrow = off[maxS]
    add = np.empty((nrow, K), dtype=np.int64)
    minel = np.empty(nrow, dtype=np.int64)
    a = np.zeros(maxS + 1, dtype=np.int64)      # non-decreasing sequence of length j (in lexicographic order)
    b = np.zeros(maxS + 1, dtype=np.int64)      # a with k inserted
    for j in range(maxS):
        for t in range(j):
            a[t] = 0
        nj = off[j + 1] - off[j]
        for m in range(nj):
            g = off[j] + m
            if j > 0:
                minel[g] = a[0]
            else:
                minel[g] = K - 1
            for k in range(K):
                # position at which k is inserted (before the first element larger than k)
                pos = j
                for t in range(j):
                    if a[t] > k:
                        pos = t
                        break
                for t in range(pos):
                    b[t] = a[t]
                b[pos] = k
                for t in range(pos, j):
                    b[t + 1] = a[t]
                # lexicographic rank among the multisets of size j+1
                n = j + 1
                r = 0
                prev = 0
                for i in range(n):
                    rr = n - 1 - i
                    r += cum[rr, b[i]] - cum[rr, prev]
                    prev = b[i]
                add[g, k] = off[j + 1] + r
            # next non-decreasing sequence in lexicographic order: find the rightmost element smaller
            # than K-1, increment it, and set all elements to its right to the same value
            if j > 0:
                t = j - 1
                while t >= 0 and a[t] == K - 1:
                    t -= 1
                if t >= 0:
                    a[t] += 1
                    for u in range(t + 1, j):
                        a[u] = a[t]
    return add, minel


@njit(cache=False)
def _build_repd_nb(K, maxS, off):
    """repd[g, i]: the community at position i (i < s) of the representative ordered assignment of class g
    of size s (number off[s] + rank). The representative assignment lists the communities of the class in
    non-increasing order, i.e., the reverse of its non-decreasing tuple; this is the ordered assignment
    that the original code uses for the class in the update of q."""
    T = off[maxS + 1]
    repd = np.zeros((T, max(maxS, 1)), dtype=np.uint8)
    a = np.zeros(maxS + 1, dtype=np.int64)      # non-decreasing sequence of length s (in lexicographic order)
    for s in range(1, maxS + 1):
        for t in range(s):
            a[t] = 0
        for m in range(off[s + 1] - off[s]):
            g = off[s] + m
            for i in range(s):
                repd[g, i] = a[s - 1 - i]
            # next non-decreasing sequence in lexicographic order (as in _build_tables_nb)
            t = s - 1
            while t >= 0 and a[t] == K - 1:
                t -= 1
            if t >= 0:
                a[t] += 1
                for u in range(t + 1, s):
                    a[u] = a[t]
    return repd


class _Tables:
    """Tables for given (K, maxS). off and M are kept both as lists of Python integers and as int64 arrays."""

    def __init__(self, K, maxS):
        M, off = _multiset_counts(K, maxS)
        if off[-1] >= 2 ** 62 or (off[maxS] * K) >= 2 ** 62:
            raise OverflowError(f"the tables are too large (K={K}, maxS={maxS}, number of multisets {off[-1]})")
        self.K = K
        self.maxS = maxS
        self.M_list = M
        self.off_list = off
        self.M = np.array(M, dtype=np.int64)
        self.off = np.array(off, dtype=np.int64)
        self.T = off[-1]                       # number of multisets of sizes 0..maxS = C(K+maxS, maxS)
        self.cum = _cum_table(K, maxS)
        self.add, self.minel = _build_tables_nb(np.int64(K), np.int64(maxS), self.off, self.cum)
        if K > 255:
            raise ValueError("K must be at most 255 (repd is uint8)")
        self.repd = _build_repd_nb(np.int64(K), np.int64(maxS), self.off)


_TABLE_CACHE = {}
_TABLE_CACHE_MAX = 4


def _get_tables(K, maxS):
    key = (int(K), int(maxS))
    tb = _TABLE_CACHE.get(key)
    if tb is None:
        if len(_TABLE_CACHE) >= _TABLE_CACHE_MAX:
            _TABLE_CACHE.pop(next(iter(_TABLE_CACHE)))
        tb = _Tables(*key)
        _TABLE_CACHE[key] = tb
    return tb


def class_list(K, s):
    """Classes (multisets of communities) of size s in the order of the rows of Q[s]
    (a list of non-decreasing tuples)."""
    return list(itertools.combinations_with_replacement(range(K), s))


# ---------------------------------------------------------------------------------------------
# Reading the training data
# ---------------------------------------------------------------------------------------------

class Data(dict):
    """Training data returned by read_lines. Keys can also be read as attributes (data.name).

    Keys (and the corresponding variables of ReadEdges in the original code):
      n2id        (N,) int64          n2id: original node id of internal id i (in order of first appearance)
      nodes       (N, maxS+1) int64   nodes: nodes[i][s] is the number of times node i appears in lines of
                                      size s (a node repeated within a line is counted each time)
      node_counts (N,) int64          nodes.sum(axis=1); the denominator in the update of theta
                                      (lines of size one included)
      obs_nodes   list (maxS+1)       obs_nodes[s] is an (n_s, s) int64 array of the nodes (internal ids, in the
                                      order of the line) of the observations of size s, in the order of the lines
      obs_labels  list (maxS+1)       obs_labels[s] is an (n_s,) int64 array of their labels
      sizes       (maxS+1,) float64   sizes: number of lines of size s
      maxS        int
    Lines of size one are included in obs_nodes[1], as in the original code; the EM iterations and the
    log-likelihood use observations of size two or larger only.
    """

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    @property
    def N(self):
        return int(len(self["n2id"]))


def _flat_arrays(data):
    """Concatenated arrays passed to the Numba kernels: (flat_nodes, obs_ptr, obs_label, size_ptr, node_counts).
    Observations are ordered by size and, within each size, in the order of the lines. The observations of
    size s are size_ptr[s], ..., size_ptr[s+1]-1. For a Data object, the arrays are computed once and kept."""
    fl = getattr(data, "_flat", None) if isinstance(data, Data) else None
    if fl is not None:
        return fl
    maxS = int(data["maxS"])
    parts_nodes, parts_lab, ptr, size_ptr = [], [], [0], np.zeros(maxS + 2, dtype=np.int64)
    n_obs = 0
    tot = 0
    for s in range(maxS + 1):
        size_ptr[s] = n_obs
        nd = np.asarray(data["obs_nodes"][s], dtype=np.int64).reshape(-1, s) if s > 0 else \
            np.zeros((len(data["obs_labels"][s]), 0), dtype=np.int64)
        lb = np.asarray(data["obs_labels"][s], dtype=np.int64).reshape(-1)
        if nd.shape[0] != lb.shape[0]:
            raise ValueError(f"numbers of node lists and labels differ for size {s}")
        parts_nodes.append(nd.reshape(-1))
        parts_lab.append(lb)
        for _ in range(nd.shape[0]):
            tot += s
            ptr.append(tot)
        n_obs += nd.shape[0]
    size_ptr[maxS + 1] = n_obs
    counts = data["node_counts"] if "node_counts" in data else np.asarray(data["nodes"]).sum(axis=1)
    fl = (np.ascontiguousarray(np.concatenate(parts_nodes), dtype=np.int64),
          np.array(ptr, dtype=np.int64),
          np.ascontiguousarray(np.concatenate(parts_lab), dtype=np.int64),
          size_ptr,
          np.ascontiguousarray(counts, dtype=np.int64))
    if np.any((fl[2] != 0) & (fl[2] != 1)):
        raise ValueError("labels must be 0 or 1")
    if isinstance(data, Data):
        data._flat = fl
    return fl


def read_lines(lines, maxS):
    """Read lines 'a_b_c label' with the same rules as ReadEdges in the original code (without a file).

    - Internal ids 0, 1, 2, ... are assigned to the nodes in the order of their first appearance.
    - The nodes of each observation are kept in the order of the line (not sorted).
    - nodes[i][s] is the number of times node i appears in lines of size s (a node repeated within a line
      is counted each time, as in the original code).
    - A line of size larger than maxS raises IndexError, and a label other than 0 or 1 raises ValueError.
    """
    maxS = int(maxS)
    node2id = {}
    n2id = []
    counts = []
    per_size = [[] for _ in range(maxS + 1)]   # (node list, label) for each size s
    for line in lines:
        e, val = line.strip().split()
        nlist = list(map(int, e.split("_")))
        s = len(nlist)
        if s > maxS:
            raise IndexError(f"a line of size {s} exceeds maxS={maxS}: {line!r}")
        lab = int(val)
        if lab not in (0, 1):
            raise ValueError(f"labels must be 0 or 1: {line!r}")
        nid_list = []
        for n in nlist:
            nid = node2id.get(n)
            if nid is None:
                nid = len(n2id)
                node2id[n] = nid
                n2id.append(int(n))
                counts.append([0] * (maxS + 1))
            counts[nid][s] += 1
            nid_list.append(nid)
        per_size[s].append((nid_list, lab))

    obs_nodes, obs_labels = [], []
    sizes = np.zeros(maxS + 1)
    for s in range(maxS + 1):
        obs_nodes.append(np.array([nl for nl, _ in per_size[s]], dtype=np.int64).reshape(len(per_size[s]), s))
        obs_labels.append(np.array([v for _, v in per_size[s]], dtype=np.int64).reshape(len(per_size[s])))
        sizes[s] = len(per_size[s])
    nodes = np.array(counts, dtype=np.int64).reshape(len(n2id), maxS + 1)
    data = Data(
        n2id=np.array(n2id, dtype=np.int64),
        nodes=nodes,
        node_counts=nodes.sum(axis=1).astype(np.int64),
        obs_nodes=obs_nodes,
        obs_labels=obs_labels,
        sizes=sizes,
        maxS=maxS,
    )
    _flat_arrays(data)                      # compute the concatenated arrays once
    return data


# ---------------------------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------------------------

def init_params(data, K, maxS):
    """Initial values (theta, Q), drawn with the global random.random() in the same order as
    InitializeParameters in the original code.

    1. For each node, in the order of the internal ids 0..N-1, random() is called K times, and
       t / np.sum(t) is the row of theta (the same operations as in the original code).
    2. For s = 2..maxS and for each class of size s in the order of the rows of Q[s], random() is called
       once, and the row is set to [qq, 1-qq]. This is done also for sizes without observations.
    """
    K = int(K)
    maxS = int(maxS)
    if maxS != int(data["maxS"]):
        raise ValueError(f"maxS={maxS} differs from maxS={data['maxS']} of the data")
    rnd = random.random                         # global generator, as in the original code
    N = len(data["n2id"])
    theta = np.empty((N, K))
    for i in range(N):
        t = np.array([rnd() for _ in range(K)])
        theta[i] = t / np.sum(t)
    M, _ = _multiset_counts(K, maxS)
    Q = [np.zeros((M[s], 2)) for s in range(maxS + 1)]
    for s in range(2, maxS + 1):
        Qs = Q[s]
        for c in range(M[s]):
            qq = rnd()
            Qs[c, 0] = qq
            Qs[c, 1] = 1 - qq
    return theta, Q


# ---------------------------------------------------------------------------------------------
# Numba kernels
# ---------------------------------------------------------------------------------------------

@njit(cache=False)
def _forward_nb(theta, obs_nodes, b0, s, off, add, F):
    """Forward pass: F[off[j] + m] is the coefficient of multiset m of size j, i.e., the sum of the products
    over the nodes n_1..n_j (j = 0..s)."""
    K = theta.shape[1]
    F[0] = 1.0
    for j in range(1, s + 1):
        for g in range(off[j], off[j + 1]):
            F[g] = 0.0
        n = obs_nodes[b0 + j - 1]
        for g in range(off[j - 1], off[j]):
            f = F[g]
            for k in range(K):
                F[add[g, k]] += f * theta[n, k]


@njit(cache=False)
def _pe_nb(qflat, v, s, off, F):
    """p_e = sum_c q_c[v] * coef_c over the classes c of size s."""
    pe = 0.0
    for c in range(off[s], off[s + 1]):
        pe += qflat[c, v] * F[c]
    return pe


@njit(cache=False)
def _backward_nb(theta, qflat, v, obs_nodes, b0, s, off, add, F, G, gpos, grad):
    """Backward pass: G[off[j] + m] = dp/dF_j[m], and gpos[j-1, k] = theta[n_j][k] * dp/dtheta[n_j][k]
    for each position j."""
    K = theta.shape[1]
    for c in range(off[s], off[s + 1]):
        G[c] = qflat[c, v]
    for j in range(s, 0, -1):
        n = obs_nodes[b0 + j - 1]
        for k in range(K):
            grad[k] = 0.0
        for g in range(off[j - 1], off[j]):
            f = F[g]
            acc = 0.0
            for k in range(K):
                gv = G[add[g, k]]
                grad[k] += f * gv
                acc += theta[n, k] * gv
            G[g] = acc                      # level j-1 (its numbers do not overlap with those of level j)
        for k in range(K):
            gpos[j - 1, k] = theta[n, k] * grad[k]


@njit(cache=False)
def _em_step_nb(theta, qflat, obs_nodes, obs_ptr, obs_label, size_ptr, node_total, maxS, off, add, repd):
    """One EM iteration (PerformIteration in the original code). Returns (theta_new, qflat_new)."""
    N = theta.shape[0]
    K = theta.shape[1]
    T = off[maxS + 1]
    acc_theta = np.zeros((N, K))
    A = np.zeros((T, 2))
    F = np.zeros(T)
    G = np.zeros(T)
    gpos = np.zeros((maxS, K))
    grad = np.zeros(K)
    for s in range(2, maxS + 1):
        for e in range(size_ptr[s], size_ptr[s + 1]):
            b0 = obs_ptr[e]
            v = obs_label[e]
            _forward_nb(theta, obs_nodes, b0, s, off, add, F)
            pe = _pe_nb(qflat, v, s, off, F)
            _backward_nb(theta, qflat, v, obs_nodes, b0, s, off, add, F, G, gpos, grad)
            # Accumulation for theta, as in the original code: the contributions of the positions are summed
            # per node, and the sum divided by p_e is added once for each position of the node in the line.
            for i in range(s):
                ni = obs_nodes[b0 + i]
                dup = False
                for i2 in range(s):
                    if i2 != i and obs_nodes[b0 + i2] == ni:
                        dup = True
                        break
                if not dup:
                    for k in range(K):
                        acc_theta[ni, k] += gpos[i, k] / pe
                else:
                    for k in range(K):
                        tot = 0.0
                        for i2 in range(s):
                            if obs_nodes[b0 + i2] == ni:
                                tot += gpos[i2, k]
                        acc_theta[ni, k] += tot / pe
            # Accumulation for q (component v only), with the representative ordered assignment of each class.
            # The product is computed in the same order as in the original code: starting from q[c][v],
            # multiply by theta[n_i][rep_c[i]] for i = 1..s, and divide by p_e. With the same order, values
            # below the smallest normal double are rounded in the same way as in the original code.
            for c in range(off[s], off[s + 1]):
                w = qflat[c, v]
                for i in range(s):
                    w *= theta[obs_nodes[b0 + i], repd[c, i]]
                A[c, v] += w / pe
    # Normalization. q: A/(A0+A1+eps) for each class of sizes 2..maxS; sizes 0 and 1 stay zero
    # (as in the original code).
    qnew = np.zeros((T, 2))
    for s in range(2, maxS + 1):
        for c in range(off[s], off[s + 1]):
            sq = A[c, 0] + A[c, 1] + 1e-10
            qnew[c, 0] = A[c, 0] / sq
            qnew[c, 1] = A[c, 1] / sq
    theta_new = np.empty((N, K))
    for i in range(N):
        st = node_total[i]
        for k in range(K):
            theta_new[i, k] = acc_theta[i, k] / st
    return theta_new, qnew


@njit(cache=False)
def _loglik_nb(theta, qflat, obs_nodes, obs_ptr, obs_label, size_ptr, maxS, off, add):
    """Log-likelihood (ComputeLikelihood in the original code): sum_e log p_e over the observations of
    sizes 2..maxS, in the order of the lines."""
    T = off[maxS + 1]
    F = np.zeros(T)
    logL = 0.0
    for s in range(2, maxS + 1):
        for e in range(size_ptr[s], size_ptr[s + 1]):
            b0 = obs_ptr[e]
            v = obs_label[e]
            _forward_nb(theta, obs_nodes, b0, s, off, add, F)
            pe = _pe_nb(qflat, v, s, off, F)
            logL += math.log(pe)
    return logL


@njit(cache=False)
def _score_nb(rows, Qs, s, off, add):
    """Prediction score p = sum_c q_c[1] * coef_c. rows is (s, K), and Qs is Q[s] (shape (C(K+s-1, s), 2))."""
    K = rows.shape[1]
    F = np.zeros(off[s + 1])
    F[0] = 1.0
    for j in range(1, s + 1):
        for g in range(off[j - 1], off[j]):
            f = F[g]
            for k in range(K):
                F[add[g, k]] += f * rows[j - 1, k]
    p = 0.0
    for c in range(off[s + 1] - off[s]):
        p += Qs[c, 1] * F[off[s] + c]
    return p


# ---------------------------------------------------------------------------------------------
# Conversion of Q
# ---------------------------------------------------------------------------------------------

def _q_to_flat(Q, tb):
    """Q (a list) as a (T, 2) array whose rows are all multisets of sizes 0..maxS in the order of their numbers."""
    if len(Q) != tb.maxS + 1:
        raise ValueError(f"length of Q ({len(Q)}) differs from maxS+1 = {tb.maxS + 1}")
    parts = []
    for s in range(tb.maxS + 1):
        a = np.asarray(Q[s], dtype=np.float64)
        if a.shape != (tb.M_list[s], 2):
            raise ValueError(f"shape of Q[{s}] {a.shape} differs from ({tb.M_list[s]}, 2)")
        parts.append(a)
    return np.ascontiguousarray(np.concatenate(parts, axis=0))


def _flat_to_q(qflat, tb):
    off = tb.off_list
    return [qflat[off[s]:off[s + 1]].copy() for s in range(tb.maxS + 1)]


# ---------------------------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------------------------

def iterate(data, theta, Q):
    """One EM iteration (PerformIteration in the original code). Returns (theta_new, Q_new).
    The inputs are not modified."""
    theta = np.ascontiguousarray(theta, dtype=np.float64)
    K = theta.shape[1]
    maxS = int(data["maxS"])
    if theta.shape[0] != len(data["n2id"]):
        raise ValueError("the number of rows of theta differs from the number of nodes")
    tb = _get_tables(K, maxS)
    qflat = _q_to_flat(Q, tb)
    obs_nodes, obs_ptr, obs_label, size_ptr, node_counts = _flat_arrays(data)
    theta_new, qflat_new = _em_step_nb(theta, qflat, obs_nodes, obs_ptr, obs_label, size_ptr,
                                       node_counts, np.int64(maxS), tb.off, tb.add, tb.repd)
    return theta_new, _flat_to_q(qflat_new, tb)


def loglik(data, theta, Q):
    """Log-likelihood of the training data (ComputeLikelihood in the original code):
    sum_e log(sum_t q[c(t)][v] prod_i theta[n_i][t_i])."""
    theta = np.ascontiguousarray(theta, dtype=np.float64)
    maxS = int(data["maxS"])
    tb = _get_tables(theta.shape[1], maxS)
    qflat = _q_to_flat(Q, tb)
    obs_nodes, obs_ptr, obs_label, size_ptr, _ = _flat_arrays(data)
    return float(_loglik_nb(theta, qflat, obs_nodes, obs_ptr, obs_label, size_ptr,
                            np.int64(maxS), tb.off, tb.add))


def fit(train_hyperedges, K, exclude=(), seed=0, n_iter=500, n_runs=10, neg_per_pos=9):
    """Fit HyGMMSBM to the training hyperedges.

    1. The training data are built with build_training_lines (with its own generator, random.Random(seed)).
    2. maxS is the largest size in the training data.
    3. random.seed(seed) is called once; the initial values are drawn with the global generator, as in
       the original code.
    4. n_runs times: the parameters are initialized, n_iter EM iterations are performed (without a
       convergence criterion), and the log-likelihood of the training data is computed. The run with the
       highest log-likelihood is retained (the first such run in case of ties; a run whose log-likelihood
       is NaN is never retained).

    Parameters
    ----------
    train_hyperedges : iterable of iterables of int
        Training hyperedges.
    K : int
        Number of communities.
    exclude : iterable of iterables of int
        Node sets that must not be used as non-hyperedges (see build_training_lines).
    seed : int
        Seed of the random number generators.
    n_iter, n_runs : int
        Number of EM iterations per run and number of runs (random initializations).
    neg_per_pos : int
        Number of non-hyperedges per training hyperedge of the same size.

    Returns
    -------
    best_loglik : float
        Log-likelihood of the retained run (-inf if no run is retained).
    params : (theta, Q, n2id) or None
        theta is the (N, K) array of membership vectors, whose row i is node n2id[i]; Q is the list of
        affinity parameters (see the module docstring); n2id is the (N,) array of the original node ids.
    info : dict
        n_pos, n_neg, maxS, capped_sizes (see build_training_lines), and run_logliks (the log-likelihood
        of each run).
    """
    lines, n_pos, n_neg, capped = build_training_lines(train_hyperedges, exclude, neg_per_pos, seed)
    maxS = max(len(l.split()[0].split("_")) for l in lines)
    data = read_lines(lines, maxS)
    tb = _get_tables(K, maxS)
    obs_nodes, obs_ptr, obs_label, size_ptr, node_counts = _flat_arrays(data)
    best = (-math.inf, None)
    run_logliks = []
    random.seed(seed)                           # InitializeParameters in the original code uses the global generator
    for _r in range(n_runs):
        theta, Q = init_params(data, K, maxS)
        qflat = _q_to_flat(Q, tb)
        for _it in range(n_iter):
            theta, qflat = _em_step_nb(theta, qflat, obs_nodes, obs_ptr, obs_label, size_ptr,
                                       node_counts, np.int64(maxS), tb.off, tb.add, tb.repd)
        L = float(_loglik_nb(theta, qflat, obs_nodes, obs_ptr, obs_label, size_ptr,
                             np.int64(maxS), tb.off, tb.add))
        run_logliks.append(L)
        if L > best[0]:
            best = (L, (theta, _flat_to_q(qflat, tb), data["n2id"]))
    return best[0], best[1], dict(n_pos=n_pos, n_neg=n_neg, maxS=maxS,
                                  capped_sizes={str(k): list(v) for k, v in capped.items()},
                                  run_logliks=run_logliks)


def _score_rows(edge, theta, idx, th_av):
    K = theta.shape[1]
    rows = np.empty((len(edge), K))
    for i, v in enumerate(edge):
        j = idx.get(int(v))
        rows[i] = theta[j] if j is not None else th_av
    return rows


def score(edge, theta, Q, n2id):
    """Probability that `edge` (an iterable of node ids) is a hyperedge, computed as in MakePredictions in
    the original code: p = sum_c Q[s][c][1] * coef_c. Nodes absent from the training data are given the
    mean of the rows of theta. The probability does not depend on the order of the nodes. It is zero for
    s <= 1 and for sizes without observations in the training data, and NaN for sizes larger than maxS."""
    theta = np.asarray(theta, dtype=np.float64)
    K = theta.shape[1]
    s = len(edge)
    if s >= len(Q):
        return float("nan")
    tb = _get_tables(K, len(Q) - 1)
    idx = {int(v): i for i, v in enumerate(n2id)}
    th_av = theta.mean(axis=0)
    rows = _score_rows(edge, theta, idx, th_av)
    Qs = np.ascontiguousarray(Q[s], dtype=np.float64)
    if Qs.shape != (tb.M_list[s], 2):
        raise ValueError(f"shape of Q[{s}] {Qs.shape} differs from ({tb.M_list[s]}, 2)")
    return float(_score_nb(rows, Qs, np.int64(s), tb.off, tb.add))


def score_many(edges, theta, Q, n2id):
    """score applied to many candidates (same values as score). Returns a float64 array."""
    theta = np.asarray(theta, dtype=np.float64)
    K = theta.shape[1]
    tb = _get_tables(K, len(Q) - 1)
    idx = {int(v): i for i, v in enumerate(n2id)}
    th_av = theta.mean(axis=0)
    Qc = [np.ascontiguousarray(Q[s], dtype=np.float64) for s in range(len(Q))]
    for s in range(len(Q)):
        if Qc[s].shape != (tb.M_list[s], 2):
            raise ValueError(f"shape of Q[{s}] {Qc[s].shape} differs from ({tb.M_list[s]}, 2)")
    out = np.empty(len(edges))
    for t, edge in enumerate(edges):
        s = len(edge)
        if s >= len(Q):
            out[t] = np.nan
            continue
        rows = _score_rows(edge, theta, idx, th_av)
        out[t] = _score_nb(rows, Qc[s], np.int64(s), tb.off, tb.add)
    return out


# ---------------------------------------------------------------------------------------------
# Estimation of the required memory and computation
# ---------------------------------------------------------------------------------------------

def estimate_resources(K, maxS, n_obs_by_size=None, N=None, ns_per_op=0.5):
    """Estimate of the size of the tables, the memory required, and the number of operations,
    without building the tables.

    Parameters
    ----------
    K, maxS : int
        Number of communities and largest size in the training data.
    n_obs_by_size : dict or sequence, optional
        {s: number of observations of size s (hyperedges and non-hyperedges)} or a sequence of length
        maxS+1. If given, the number of operations per iteration is estimated.
    N : int, optional
        Number of nodes (memory for theta).
    ns_per_op : float
        Assumed time per operation in nanoseconds (used only for the rough time estimate).

    Main entries of the returned dict
    ---------------------------------
    n_multisets[s]          C(K+s-1, s), the number of classes of size s
    total_multisets         number of multisets of sizes 0..maxS, C(K+maxS, maxS)
    add_table_entries       number of entries of the table add, K * C(K+maxS-1, maxS-1)
    bytes_tables            tables add and minel (int64) and repd (uint8, T x maxS)
    bytes_work              work arrays of one iteration (forward and backward arrays; input, accumulator,
                            and output of q)
    bytes_peak_est          estimate of the peak memory (tables, work arrays, copies of Q as lists, and theta)
    ops_per_obs[s]          multiply-adds per observation of size s (forward K*C(K+s-1, s-1), backward
                            twice as many, and s*C(K+s-1, s) for the products of the representative
                            assignments)
    upstream_ops_per_obs[s] s*K^s in the original code (for reference)
    ops_per_iter, seconds_per_iter_est   if n_obs_by_size is given
    """
    K = int(K)
    maxS = int(maxS)
    M, off = _multiset_counts(K, maxS)
    T = off[maxS + 1]
    nrow = off[maxS]
    add_entries = nrow * K
    bytes_tables = add_entries * 8 + nrow * 8 + (maxS + 1) * (K + 1) * 8 + T * max(maxS, 1)
    bytes_work = 2 * T * 8 + 3 * T * 2 * 8            # F and G; qflat (input), A, and qnew
    bytes_q_list = 3 * T * 2 * 8                       # Q as lists (input, output, and the copy of the best run)
    bytes_theta = 0 if N is None else 4 * int(N) * K * 8
    ops = {}
    up_ops = {}
    for s in range(2, maxS + 1):
        ops[s] = 3 * K * off[s] + s * M[s] + 3 * M[s] + 3 * s * K
        up_ops[s] = s * K ** s
    res = dict(
        K=K, maxS=maxS,
        n_multisets={s: M[s] for s in range(maxS + 1)},
        total_multisets=T,
        add_table_entries=add_entries,
        fits_int64=(T < 2 ** 62 and add_entries < 2 ** 62),
        bytes_tables=bytes_tables,
        bytes_work=bytes_work,
        bytes_peak_est=bytes_tables + bytes_work + bytes_q_list + bytes_theta,
        table_build_ops=sum(M[j] * K * (2 * j + 2) for j in range(maxS)),
        ops_per_obs=ops,
        upstream_ops_per_obs=up_ops,
    )
    if n_obs_by_size is not None:
        if isinstance(n_obs_by_size, dict):
            cnt = {int(s): int(n) for s, n in n_obs_by_size.items()}
        else:
            cnt = {s: int(n) for s, n in enumerate(n_obs_by_size)}
        tot = sum(cnt.get(s, 0) * ops[s] for s in range(2, maxS + 1))
        res["ops_per_iter"] = tot
        res["seconds_per_iter_est"] = tot * ns_per_op * 1e-9
    res["GB_peak_est"] = res["bytes_peak_est"] / 1e9
    return res


def estimate_from_lines(lines, K, ns_per_op=0.5):
    """estimate_resources for the training data `lines` (the output of build_training_lines): maxS, the
    number of observations of each size, and the number of nodes are counted from the lines. The time of
    one fit is roughly seconds_per_iter_est * n_iter * n_runs."""
    cnt = {}
    nodes = set()
    for l in lines:
        nl = l.split()[0].split("_")
        cnt[len(nl)] = cnt.get(len(nl), 0) + 1
        nodes.update(nl)
    maxS = max(cnt)
    return estimate_resources(K, maxS, cnt, N=len(nodes), ns_per_op=ns_per_op)
