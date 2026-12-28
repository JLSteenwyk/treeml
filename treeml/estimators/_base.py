import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.base import BaseEstimator

from treeml._eigenvectors import extract_phylo_eigenvectors
from treeml._whitening import phylo_whiten, phylo_unwhiten, phylo_whiten_features


class PhyloCache:
    """Results derived from one tree, kept while a search fits many models.

    Every candidate of a hyperparameter search uses the same species in a given
    fold, so their covariance matrix, eigenvectors and whitened features only
    need to be computed once. A cache must not be shared between trees.
    """

    def __init__(self, max_bytes: int = 2**30):
        self.max_bytes = max_bytes
        self._bytes = 0
        self._values = {}

    def get(self, key, compute):
        """Return the arrays stored for key, computing them if needed."""
        if key in self._values:
            return self._values[key]
        value = compute()
        size = sum(getattr(item, "nbytes", 0) for item in value)
        if self._bytes + size <= self.max_bytes:
            self._values[key] = value
            self._bytes += size
        return value

    def clear(self):
        self._values.clear()
        self._bytes = 0


class PhyloBaseEstimator(BaseEstimator):
    """Base class for phylogenetic ML estimators."""

    def __init__(
        self,
        include_eigenvectors: bool = True,
        eigenvector_variance: float = 0.90,
        whiten_features: bool = True,
        **kwargs,
    ):
        self.include_eigenvectors = include_eigenvectors
        self.eigenvector_variance = eigenvector_variance
        self.whiten_features = whiten_features

    # Set by a hyperparameter search for the duration of a fit or predict call
    _phylo_cache = None

    def _cached(self, key, compute):
        if self._phylo_cache is None:
            return compute()
        return self._phylo_cache.get(key, compute)

    def _whiten_features(self, X, vcv, ordered_names):
        if self._phylo_cache is None:
            return phylo_whiten_features(X, vcv)
        X_white, L = self._cached(
            ("whitened", tuple(ordered_names), X.dtype.str, X.tobytes()),
            lambda: phylo_whiten_features(X, vcv),
        )
        # the inner model is allowed to overwrite its input
        return X_white.copy(), L

    def _extract_eigenvectors(self, tree, ordered_names, vcv):
        def extract():
            E, info = extract_phylo_eigenvectors(
                tree, ordered_names,
                variance_threshold=self.eigenvector_variance,
                vcv=vcv,
            )
            # E is a view that would keep all eigenvectors in memory
            return E.copy(), info

        return self._cached(
            ("eigenvectors", tuple(ordered_names), self.eigenvector_variance),
            extract,
        )

    @staticmethod
    def _validate_tree(tree):
        """Warn about tree issues that affect phylogenetic correction."""
        root = tree.root
        if len(root.clades) > 2:
            warnings.warn(
                "Tree root has more than 2 children, which suggests an "
                "unrooted tree. Phylogenetic correction depends on root "
                "placement — consider rooting the tree first.",
                UserWarning,
                stacklevel=6,
            )
        terminals = tree.get_terminals()
        missing = [t.name for t in terminals if t.branch_length is None]
        if missing:
            warnings.warn(
                f"Tree has {len(missing)} terminal(s) with missing branch "
                f"lengths (e.g., {missing[0]!r}). This will produce "
                f"incorrect phylogenetic corrections.",
                UserWarning,
                stacklevel=6,
            )

    def _build_vcv(
        self,
        tree,
        ordered_names: List[str],
        gene_trees: Optional[List] = None,
    ) -> np.ndarray:
        self.tree_ = tree
        self.species_names_ = list(ordered_names)
        self.gene_trees_ = gene_trees

        def build():
            self._validate_tree(tree)
            if gene_trees is not None:
                from phykit.services.tree.vcv_utils import build_discordance_vcv
                return build_discordance_vcv(tree, gene_trees, ordered_names)
            from phykit.services.tree.vcv_utils import build_vcv_matrix
            return build_vcv_matrix(tree, ordered_names), None

        vcv, metadata = self._cached(
            ("vcv", tuple(ordered_names), gene_trees is not None), build
        )
        if gene_trees is not None:
            self.discordance_metadata_ = metadata
        return vcv

    def _augment_features(
        self,
        X: np.ndarray,
        tree,
        ordered_names: List[str],
        gene_trees: Optional[List] = None,
    ) -> Tuple[np.ndarray, Dict]:
        need_vcv = self.include_eigenvectors or self.whiten_features
        if not need_vcv:
            return X, {"n_components": 0}

        vcv = self._build_vcv(tree, ordered_names, gene_trees=gene_trees)

        if self.whiten_features:
            X, L = self._whiten_features(X, vcv, ordered_names)
            self.L_features_ = L

        if not self.include_eigenvectors:
            return X, {"n_components": 0}

        E, info = self._extract_eigenvectors(tree, ordered_names, vcv)
        X_aug = np.column_stack([X, E])
        return X_aug, info

    def _augment_features_predict(
        self,
        X_new: np.ndarray,
        tree,
        species_names: Optional[List[str]],
        n_eigenvector_cols: int,
        gene_trees: Optional[List] = None,
    ) -> Tuple[np.ndarray, bool]:
        need_phylo = n_eigenvector_cols > 0 or self.whiten_features
        if not need_phylo:
            return X_new, tree is not None

        if tree is not None and species_names is not None:
            vcv = self._build_vcv(
                tree, species_names, gene_trees=gene_trees
            )

            if self.whiten_features:
                X_new, _ = self._whiten_features(X_new, vcv, species_names)

            if n_eigenvector_cols > 0:
                E, _ = self._extract_eigenvectors(tree, species_names, vcv)
                if E.shape[1] < n_eigenvector_cols:
                    pad = np.zeros((E.shape[0], n_eigenvector_cols - E.shape[1]))
                    E = np.column_stack([E, pad])
                elif E.shape[1] > n_eigenvector_cols:
                    E = E[:, :n_eigenvector_cols]
                X_new = np.column_stack([X_new, E])

            return X_new, True
        else:
            warnings.warn(
                "No tree provided for prediction. "
                "Predictions made without phylogenetic correction.",
                UserWarning,
                stacklevel=2,
            )
            if n_eigenvector_cols > 0:
                zeros = np.zeros((X_new.shape[0], n_eigenvector_cols))
                X_new = np.column_stack([X_new, zeros])
            return X_new, False
