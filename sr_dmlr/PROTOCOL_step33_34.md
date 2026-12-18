# Protocol fixed BEFORE execution (2026-12-14, 00:50 UTC)

Purpose: answer pre-submission review points (formal-privacy comparator, audit without the facial block,
AUROC below 0.5 on the full record, multisite harmonisation). No variant will be added after reading results,
and all results will be reported.

## step33 (30 seeds 0-29, same splits, same trained SR-DMLR per seed, same members / non-members / reference as step13)
Generators of the clinical block z_c:
- gauss (existing), smote (existing),
- dp_eps1, dp_eps3, dp_eps10: differentially private class-conditional Gaussian.
  Each training latent z_c row is clipped to L2 norm C = 3. Per class, the mean and the second-moment matrix are
  released with the Gaussian mechanism, epsilon split equally between them, delta = 1e-5, replace-one sensitivity
  2C/n for the mean and 2C^2/n for the second moment; covariance = M2 - mu mu^T projected to the nearest PSD matrix
  (eigenvalues floored at 1e-3). Class sizes are treated as public.
For each generator: STRT AUROC (logistic regression, P.clf_auc, LR) on held-out real participants;
DCR, kNN-5 and DOMIAS on (a) z_c, (b) full record, (c) record without the facial block [z_c, z_x].
Diagnostic of AUROC < 0.5 (gauss and smote): AUROC of the three attacks on the foreign blocks alone [z_b, z_x];
mean per-dimension variance of the foreign blocks for members vs non-members.

## step34 leave-one-site-out with ComBat (20 sites, same folds and seeds as step25)
- Harmonisation: ComBat (neuroCombat, parametric, empirical Bayes) on the 19,900 connectivity features with site as batch
  and NO biological covariate (diagnosis would leak labels). Fitted on all participants (transductive, label-free),
  as the site centring of step25.
- Methods: SR-DMLR (gauss), SMOTE-only, Concatenation, Real. (Flat VAE omitted for compute.)
- Primary criterion: per-site AUROC, compared with the existing "none" and "center" results of step25.
