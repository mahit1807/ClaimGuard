# Phase 5 — Full-stack portal validation

## Runtime
- React/Vite prebuilt frontend, FastAPI JSON/multipart endpoints, SQLite private local workspace.
- Historical data: 100,000 simulated orders, 6,000 synthetic customers, 180 synthetic restaurants, 4,599 simulated claims.
- Selected model: actual augmented EfficientNet-B0 image feature extractor and learned classifier,
  exact-byte and perceptual duplicate matching, and 50/25/25 late fusion of behavior/image/duplicate component scores.
- Startup seeds six fictional pending claims using eligible orders and actual inference of available modalities.
  Seed claims have no attached images; testing new uploads exercises the image model.

## Verified checks
- API: actual image upload, score, matching repeated bytes across orders belonging to different customers,
  input/amount checks, claim uniqueness, protected reviewer routes, customer ownership and private evidence,
  evidence requests, resubmission, approval/decline, audit history and persistence after reboot.
- SQLite integrity and foreign keys checked on a temporary test DB; packaged seed unchanged.
- Browser: production Vite build launched in headless Chromium at 1440×1000.
  Signed in, viewed overview, model evaluation, customer profile, signed in as customer, submitted a
  test image, opened the claim as reviewer, and recorded simulated approval. No uncaught browser errors.
- Regression: 5 tests in test_claimguard_phase4 and test_portal passed. Random image fixtures
  intentionally exercise transport and inference rather than semantic detection quality.
- Captured actual screenshots in this directory. The claim image is a random software test fixture,
  not food evidence or proof of classifier accuracy.

## Validity limits
- Historical behavioral data and related metrics are simulated; image classifier is experimental.
- The cross-category image test detected only 2 of 36 manipulated images (5.6% recall).
- Synthetic fusion AUROC 0.806 and recall 30.8% at the chosen threshold are not real-world metrics.
- The prototype uses local-only shared demonstration credentials and never moves money.
- Windows launcher was prepared for Python 3.12, but the Windows OS itself was not available to test;
  internet access is required for initial dependencies and uncached EfficientNet weights.
