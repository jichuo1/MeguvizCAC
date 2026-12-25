"""Host prediction adapter for the numeric trees fitted by the standalone trainer."""

import numpy as np
from sklearn.ensemble._hist_gradient_boosting.common import PREDICTOR_RECORD_DTYPE
from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor


class NativeForest:
    def __init__(self, base, edges, trees):
        self.base = float(base)
        self.edges = edges
        self.trees = []
        self.empty = np.zeros((0, 8), dtype=np.uint32)
        self.features = np.zeros(len(edges), dtype=np.uint32)
        for tree in trees:
            nodes = np.zeros(len(tree), dtype=PREDICTOR_RECORD_DTYPE)
            leaves = tree["feature"] == 0xFFFFFFFF
            nodes["is_leaf"] = leaves
            for field in ("value", "count", "left", "right"):
                nodes[field] = tree[field]
            for i in np.flatnonzero(~leaves):
                f, b, l, r = (int(tree[k][i]) for k in ("feature", "bin", "left", "right"))
                if f >= len(edges) or b >= len(edges[f]) or not (i < l < len(tree) and i < r < len(tree)):
                    raise ValueError("invalid native split")
                nodes["feature_idx"][i], nodes["bin_threshold"][i] = f, b
                nodes["num_threshold"][i] = edges[f][b]
                nodes["missing_go_to_left"][i] = tree["count"][l] > tree["count"][r]
            self.trees.append(TreePredictor(nodes, self.empty, self.empty))

    def decision_function(self, features):
        x = np.asarray(features, dtype=np.float64, order="C")
        if x.ndim != 2 or x.shape[1] != len(self.edges):
            raise ValueError("invalid native forest input shape")
        result = np.full(len(x), self.base)
        for tree in self.trees:
            result += tree.predict(x, self.empty, self.features, 1)
        return result
