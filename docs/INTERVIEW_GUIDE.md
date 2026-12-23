# ClaimGuard AI — project explanation and interview preparation

Use this as a learning checklist, not a script to claim expertise you do not have. Run the app yourself, read the relevant modules, and reproduce one benchmark before presenting.

## 30-second pitch

Food delivery platforms receive refund requests with images, some of which can be manipulated or reused. ClaimGuard is a human-reviewed investigation prototype that combines an image provenance model, perceptual duplicate matching, and customer/restaurant history from a simulated marketplace. It prioritizes review, explains individual signals, and preserves evidence and decisions in an auditable full-stack workflow. I tested model robustness on an unseen category and kept the incumbent model when the new candidate failed to generalize.

## Five-minute demo

1. On the customer portal, show order history and request a refund with a photo you own.
2. Use a second fictional account or order to submit the same image, then switch to reviewer. Open the later claim and compare the prior preview.
3. Explain why duplicate evidence is not synonymous with fraud. Show the customer and restaurant profile and claim-rate denominator.
4. Explain the three components of the review score. Click "Inspect model contributions". Request additional evidence; resubmit as the customer and show the retained analysis history.
5. Record a simulated decision and show the Model evaluation page. Point out the low fresh-category recall rather than hiding it.

## Know the implementation end-to-end

| Step | What happens | Read |
|---|---|---|
| Upload | Validates ownership, amount, file type, size and pixels; temporary raw image and locally stored normalized preview | portal/api.py, portal/service.py |
| Image preprocessing | EXIF orientation, RGB, common 320×320 JPEG, torchvision preprocessing | optimize_fraudbench.py, infer_optimized.py |
| ML model | Frozen feature extractor, StandardScaler, binary logistic head. New experiment also tested engineered features, forests and other CNNs. | augment_genuine.py, improve_image_model.py |
| Duplicate | Exact hash, decoded-pixel hash, perceptual features, Hamming distance; compare earlier different orders | claimguard/fingerprints.py |
| History | SQL features from orders and claims available before analysis; exclude target order; smooth low-count rates | claimguard/features.py |
| Fusion | Each component produces a score; weighted combination and validation threshold | train_claim_risk.py, claimguard/risk.py |
| Manual review | Session roles, ownership, review state transition, immutable past analysis runs and audit events | portal/store.py, portal/service.py |
| Evaluation | Grouped and temporal splits, generator holdout, compression stress, held-out category | split_fraudbench.py, phase6_holdout.py |

## Likely interview questions

**Why not only detect AI images?** An AI-image score cannot prove refund fraud, and manipulated photos can overlap with legitimate claims. Reuse and transaction context offer separate signals; all decisions require human review.

**Why transfer learning?** Limited labeled data makes a full deep CNN likely to overfit. Frozen ImageNet CNNs give reusable embeddings; a learned logistic head is inexpensive and reproducible.

**How does logistic regression work here?** Its learned weighted sum plus intercept passes through a sigmoid to produce a class score. StandardScaler centers/scales features on training data only; class balance helps the minority class in the training objective. It is not calibrated for real-world fraud prevalence.

**Why grouped splitting rather than random image splitting?** Manipulated versions of the same source review can be near-duplicates. Random splitting leaks review content. Group and near-duplicate clustering keep related images together. One generator is withheld from training.

**Why use precision/recall and AUROC rather than accuracy?** Fraud may be rare. Accuracy can hide missed positives. Recall measures detected positives; FPR measures genuine images incorrectly flagged; AUROC measures ranking across thresholds. The threshold must reflect error costs; validation FPR constraints did not always transfer.

**What did Phase 6 improve and what failed?** The candidate raised reused delivery test recall from 34.2% to 42.1% and lowered standard-view genuine flags from 9.3% to 4.7%. It had worse compressed FPR and poor new-category recall (1/48 vs 2/48). Keeping the incumbent prevents an unjustified promotion, and changing it would require fusion retraining. These are research metrics, not real refund results.

**What's the difference between SHA-256 and perceptual hashing?** SHA-256 detects exact byte equality. Pixel hashes ignore encoding changes that preserve pixels. Perceptual hashes compress visual structure/gradients into bit signatures; low Hamming distance suggests visual similarity. It may mistake similar-looking but genuinely different images, so review is required.

**How did you prevent history leakage?** SQL conditions restrict previous orders/claims/resolution times to the current analysis time and exclude the current order. The fusion dataset also uses chronological train/validation/test splits. Synthetic target labels are never live features.

**How is a profile's claim rate computed?** Count delivered orders in the 90-day cohort that already have a prior claim, divide by delivered cohort after Beta(1,19) smoothing. Specifically (claimed orders + 1)/(orders + 20). This avoids an extreme 100% estimate for one claim on one order.

**Why late fusion instead of concatenating all features?** Late fusion gives interpretable contributions and allows modality ablations. On synthetic validation the selected full-modality model used 50/25/25 weights for behavior/image/duplicate components; weights were chosen empirically, not universal values.

**What happens with no image?** The system has an explicit has_image indicator and neutral placeholder score, not a fabricated AI detection. The claim still enters review. Human reviewer may request evidence.

**What is explainable about the model?** The reviewer sees weighted component scores and selected local per-feature contributions from logistic regression/XGBoost. These are explanations of model output, not proof or causal attribution. Prior snapshot history is retained.

**Why SQLite?** Simple local reproducibility, relational integrity and persistence without a database server. A real high-concurrency deployment would need production database storage, secure identity, scalable inference, access policies and monitoring.

**What would you improve next?** Acquire ethically authorized actual claim data and independent generator diversity. Validate subgroup error rates, calibration and new-phone/compression distribution, start in shadow mode with reviewer feedback, and never use this prototype for automatic financial decisions.

## Resume options (only claim work you can demonstrate)

**ClaimGuard AI | Multimodal Refund Investigation | Python, FastAPI, React, SQLite, ML**

- Built a full-stack investigation prototype combining CNN image embeddings, perceptual duplicate matching and point-in-time SQL customer/restaurant features; simulated 100,000 orders and 4,599 claims.
- Implemented explainable late fusion and a human-reviewed evidence/decision workflow; achieved 0.806 AUROC on a chronological synthetic claim test and 90.3% recall on controlled duplicate transformations.
- Benchmarked image classifiers under group/generator holdout, JPEG stress and domain shift; documented limitations and preserved the incumbent when candidate transfer degraded.

Never call the synthetic data real platform records, say the system is integrated with Swiggy/Zomato, claim production performance or say it automatically approves/rejects real refunds. Credit the dataset authors and be transparent about AI-assisted development.
