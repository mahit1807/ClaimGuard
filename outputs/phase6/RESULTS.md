# Phase 6 results — model evaluation and release hardening

## Image experiment
- Compared 28 validation candidates (including the incumbent at original and re-derived thresholds) using the delivery training groups and additional genuine Food-101 development photos.
- Joint validation target: at most 5% genuine false flags on both standard and compressed views in both domains, and at most 10% on the damaged-genuine subset.
- Winner: concatenated EfficientNet-B0, frequency/texture, ResNet50, and ConvNeXt-Tiny embeddings, with class-balanced logistic regression (C=0.01). Validation worst-view recall 44.0% versus 38.4% incumbent; mean AUROC .802 versus .767. Frozen before the new holdout was evaluated.
- Previously reused delivery test, standard view: AUROC .745 vs .679; recall 48/114 (42.1%) vs 39/114 (34.2%); genuine false flags 2/43 (4.7%) vs 4/43 (9.3%). Under stress, candidate false flags 5/43 (11.6%), exceeding incumbent 4/43.
- Food-101 external genuine diagnostic: candidate 0/60 false flags, incumbent 1/60 in both views.
- Fresh category: 88 hotel review images (40 genuine, 48 manipulated) from same pinned FraudBench benchmark. Standard candidate AUROC .609 versus .641 incumbent; recall 1/48 vs 2/48; flags on genuine 1/40 vs 0/40. Both models have very weak domain-shift recall. See confidence intervals and compressed-view results in image/fresh_category_holdout.json.
- **Promotion decision: keep the existing active image and fusion model.** New candidate and scores are research artifacts; the application displays findings but does not use candidate predictions to alter its risk score.

## Reproduction
After following earlier data acquisition commands in docs/DEVELOPMENT_HISTORY.md:
```bash
python improve_image_model.py
python phase6_holdout.py acquire
python phase6_holdout.py evaluate
```
The holdout is only scored after selection. Cached features are reused when available.
Use `python improve_image_model.py --evaluate-frozen` to re-evaluate the existing frozen candidate without refitting; manifests and score files document provenance, not original images. Training and data acquisition require internet and significant CPU/download time. No raw benchmark images are bundled.

## Portal improvements
- Priority-first / newest-first ordering; authenticated earlier-evidence previews for reviewers.
- Analysis-run persistence, including earlier image score, risk score, duplicate count, flags and evidence reference. Legacy DB migration preserves the latest existing snapshot, not unrecoverable earlier versions.
- Reviewer-only model comparison and run history; customers cannot access risk details or other customers' evidence.
- Trusted local hosts check. Still a localhost-only shared-password research demo.

## Verification
- All 11 regression/integration tests passed, including actual inference, role and ownership checks, previous-evidence access, resubmission history, durable simulated decisions and database integrity.
- Production frontend compiled successfully. Headless Chromium exercised two customer uploads, reviewer duplicate preview, model evaluation, evidence request, customer resubmission, review history and approval, with no page errors. Screenshots contain clearly marked synthetic test fixtures.
- 15 serial local TestClient submissions with 250×200 generated JPEGs, actual model and DB: cold upload 2045.8 ms, warm median 36.7 ms, warm p95 44.6 ms (14 warm observations). Not a network or production performance guarantee.
- Dockerfile, localhost Compose and GitHub workflow provided. Docker/Windows runtime and online GitHub Actions were not available to execute; no public deployment or GitHub repository was created.
