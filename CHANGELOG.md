## Unreleased

- Faster `PhyloGridSearchCV` and `PhyloRandomizedSearchCV`, with the same results. Covariance matrices, eigenvectors and whitened features are computed once per fold instead of once per candidate.

## 0.1.1

- Documentation improvements and expanded FAQ

## 0.1.0

Initial release with:
- PhyloRandomForestRegressor and PhyloRandomForestClassifier
- PhyloGradientBoostingRegressor and PhyloGradientBoostingClassifier
- PhyloSVMRegressor and PhyloSVMClassifier
- PhyloKNNRegressor and PhyloKNNClassifier
- PhyloRidge, PhyloLasso, and PhyloElasticNet regressors
- PhyloDistanceCV and PhyloCladeCV cross-validation splitters
- PhyloGridSearchCV and PhyloRandomizedSearchCV hyperparameter tuning
- phylo_feature_importance() comparative report
- phylo_shap() SHAP explainability with PhyloSHAPResult container
- phylo_model_comparison() benchmarking utility
- save_model() and load_model() serialization
- load_data() convenience function
- Eigenvector augmentation and phylogenetic whitening
- Validated against R's ape package to machine epsilon precision
