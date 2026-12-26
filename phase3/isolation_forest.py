"""Isolation Forest implemented from scratch with NumPy only.

Idea: anomalies are few and different, so random splits isolate them in
FEW steps. Normal points need MANY splits. Short average path = suspicious.

Reference: Liu, Ting and Zhou, "Isolation Forest", 2008.
"""
import math
import numpy as np

EULER = 0.5772156649


def avg_path_length(n):
    """Average path length of an unsuccessful search in a binary tree of n items.
    Used to normalise path lengths so scores are comparable."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (math.log(n - 1) + EULER) - 2.0 * (n - 1) / n


class IsolationForest:
    def __init__(self, n_trees=200, sample_size=256, contamination=0.04, random_state=42):
        self.n_trees = n_trees
        self.sample_size = sample_size
        self.contamination = contamination
        self.random_state = random_state

    # ---------- building ----------
    def _build(self, X, depth, max_depth):
        n = X.shape[0]
        if depth >= max_depth or n <= 1:
            return ("leaf", n)
        lo, hi = X.min(axis=0), X.max(axis=0)
        usable = np.where(hi > lo)[0]              # features that can still be split
        if len(usable) == 0:
            return ("leaf", n)
        feat = int(self.rng.choice(usable))        # random feature
        split = self.rng.uniform(lo[feat], hi[feat])   # random split value
        left = X[:, feat] < split
        return ("node", feat, split,
                self._build(X[left], depth + 1, max_depth),
                self._build(X[~left], depth + 1, max_depth))

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.rng = np.random.default_rng(self.random_state)
        self.psi = min(self.sample_size, X.shape[0])
        max_depth = int(math.ceil(math.log2(max(self.psi, 2))))
        self.trees = []
        for _ in range(self.n_trees):
            sample = X[self.rng.choice(X.shape[0], self.psi, replace=False)]
            self.trees.append(self._build(sample, 0, max_depth))
        self.train_scores_ = self.score_samples(X)
        self.threshold_ = np.quantile(self.train_scores_, 1 - self.contamination)
        return self

    # ---------- scoring ----------
    def _paths(self, node, X, idx, depth, out):
        if node[0] == "leaf":
            out[idx] = depth + avg_path_length(node[1])
            return
        _, feat, split, left, right = node
        go_left = X[idx, feat] < split
        if go_left.any():
            self._paths(left, X, idx[go_left], depth + 1, out)
        if (~go_left).any():
            self._paths(right, X, idx[~go_left], depth + 1, out)

    def score_samples(self, X):
        """Anomaly score between 0 and 1. Closer to 1 = more unusual."""
        X = np.asarray(X, dtype=float)
        total = np.zeros(X.shape[0])
        for tree in self.trees:
            out = np.zeros(X.shape[0])
            self._paths(tree, X, np.arange(X.shape[0]), 0, out)
            total += out
        mean_path = total / len(self.trees)
        return 2.0 ** (-mean_path / avg_path_length(self.psi))

    def predict(self, X):
        """True = anomaly."""
        return self.score_samples(X) >= self.threshold_
