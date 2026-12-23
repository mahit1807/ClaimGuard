# ClaimGuard image and claim-risk model card

## Intended purpose and users

Research prototype to assist investigation of potentially manipulated or reused refund images, in a controlled simulated food-delivery marketplace. An internal reviewer examines evidence and independently records a decision. A high score is neither evidence that the customer lied nor a calibrated probability of fraud. There is no automated refund or customer penalty.

## Data and splits

FraudBench's delivery subset contained 800 examples: 200 genuine photos (including damaged items), 600 manipulated images from six generators. Review groups and near-duplicate clusters were segregated across train/validation/test; the designated unseen generator was kept entirely out of fitting. After 81 excluded holdout-generator training/validation images, 392 training, 170 validation and 157 test examples were used. The delivery test has been examined during earlier phases and is exploratory, not blind. Food-101 adds 120 genuine training and 40 genuine validation examples with a distinct 60-image external genuinely photographed sample. No external samples are used to fit the heads.

The new Phase 6 locked test uses 88 images from the Hotels & Accommodations category within the pinned FraudBench source, with 40 genuine and 48 manipulated images, selected via seed 606 from 58 review groups. It is a new category, not a food-domain or independent-source production test. Pixel hashes were disjoint from prior delivery/grocery samples. The independent category is used only after freezing the chosen validation candidate.

## Methods

- **Incumbent:** ImageNet EfficientNet-B0, 1280-dimensional embedding; class-balanced logistic regression and StandardScaler. Common resizing to 320×320 and JPEG quality 90 at serving; quality 65 for stress tests. Validation threshold 0.763457.
- **Candidate:** concatenate 1280 EfficientNet, 494 frequency/texture, 2048 ResNet50 and 768 ConvNeXt-Tiny features (4590 total). Class-balanced logistic regression C=0.01; threshold 0.781212. Candidate selected from linear and tree models by maximizing minimum recall over standard and compressed validation while constraining genuine false flags to 5% in each genuine validation domain and limiting flags on genuine damaged photos to 10%. All preprocessing estimators fit only on training examples. The previous incumbent is an explicit comparator.
- **Duplicate matching:** exact SHA-256, decoded-pixel hash, and pHash/dHash similarity across rotation/crop variants. Threshold 11 from validation. A match is only a reason to investigate.
- **Claim-level fusion:** 50% behavior XGBoost, 25% image logistic, 25% duplicate logistic (not image class score itself). Trained on simulated historical outcomes using time-aware feature extraction and temporal splits. Explicit missing image indicator. Model explanations reflect contributions, not causal reasons for fraud.

## Results (standard JPEG, unless stated)

| Metric | Active incumbent | Frozen candidate |
|---|---:|---:|
| Worst-view validation recall | 38.4% | 44.0% |
| Mean validation AUROC | .767 | .802 |
| Delivery test AUROC | .679 | .745 |
| Delivery test recall | 39/114 | 48/114 |
| Delivery false flags | 4/43 | 2/43 |
| Delivery compressed false flags | 4/43 | 5/43 |
| Food-101 external false flags | 1/60 | 0/60 |
| New hotel-category test AUROC | .641 | .609 |
| New hotel AUROC 95% cluster bootstrap interval | [.526, .746] | [.498, .715] |
| New hotel recall | 2/48 | 1/48 |
| New hotel genuine false flags | 0/40 | 1/40 |

Intervals resample review groups rather than individual photos; this small benchmark does not establish a statistically reliable superiority claim. A previous Grocery category holdout for the incumbent detected only 2/36 manipulated images. The new candidate's weak transfer does not justify swapping it into the portal. The Phase 4 fusion scores are kept consistent with the incumbent's simulated image-score pools.

## Key risks and safeguards

- **Distribution shift:** unknown generators, localized edits, heavy compression, screenshots, and phone cameras may defeat image classifiers. No claim of universal AI-image detection.
- **False flags and customer harm:** a genuine claim can include damaged food or frequent legitimate refunds. Customer history is not a permanent trust grade. Prior human decisions do not become verified fraud labels. Protect appeal and evidence-resubmission opportunities.
- **Simulation:** behavior metrics depend on an assumed generator and sampled image scores; no real refund-fraud labels, prevalence estimates, financial savings, or operational effectiveness have been established.
- **Data governance:** raw uploads are handled temporarily; a JPEG preview, hashes, score snapshots and review records are stored locally. Limit evidence access and avoid real customer data in this demo. Production needs data retention, consent, privacy, account security, accessibility, monitoring and legal review.
- **Action limitation:** review scoring prioritizes queues only. Approval/decline and notes are human actions with simulated amounts; no money moves.
- **Future:** source-diverse representative real claim data, separate development and untouched external tests, new generator and compression checks, calibration and subgroup/customer fairness evaluation, causal review of error costs, and a prospective shadow-mode trial before real adoption.
