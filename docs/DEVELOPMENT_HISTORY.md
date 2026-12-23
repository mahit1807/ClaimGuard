# ClaimGuard AI | Image baseline
Pipeline test only. The authors’ two public preview grids each supply 30 crops.
Source https://github.com/xjken/FoodSynthetics
The full archive required Google sign-in. No images are redistributed.

## Windows PowerShell (Python 3.12)
Run inside the extracted directory. Internet required for packages, grids and pretrained weights.
```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe samples.py
.venv\Scripts\python.exe -m unittest
.venv\Scripts\python.exe train.py data/demo outputs/run1
```
Choose a fresh output folder each run. CUDA is selected when available in PyTorch.
Tested with CPU torch 2.16.0, torchvision 0.29.2, sklearn 1.8.0, Pillow 13.0.0, numpy 2.3.5, joblib 1.5.3.

## What happened
Each 7500 by 2250 grid is sliced into 10 columns and 3 rows with an inset of 65 pixels.
An audit drops corrupt files and exact decoded duplicates and stops on conflicting labels.
Frozen ImageNet ResNet18 produces 512 features. Logistic regression learns the binary classification head.
The bundled outputs/demo run uses seed 42 and 48 training images. On 12 held out crops, one real image was flagged and all six generated images were flagged.
Matrix rows are actual real, AI and columns predicted real, AI. Only load trusted joblib files.

## Limits
Both splits share the same two source grids. These numbers only check the pipeline.
No evidence of performance on phone photos, localized edits or refund fraud.
For exploratory runs use train.py data/custom outputs/run2 with real/ and ai/ subdirectories.
Preserve the original archive splits separately. Before reporting full results implement source-group splits, near-duplicate checks, generator holdout and a separate phone-photo test with compression. Human review remains essential.

# Phase 2: FraudBench food-delivery benchmark

FoodSynthetics archive access remains restricted. This phase uses the publicly downloadable
[FraudBench release](https://huggingface.co/datasets/TristanYan/FraudBench)
([paper](https://arxiv.org/abs/2605.08820), [authors' code](https://github.com/Tristan0318/FraudBench)),
revision `27d94c1a4c4b087845f8a8e916473cdd6a5c6011`. Dataset license CC BY-NC-SA 4.0.
Use for academic research and respect the license and original source rights. Raw images and
review text are not included in this archive. Do not treat this benchmark as production claims.

The Delivery, Pickup & Dine-Out subset includes 100 real positive (undamaged),
100 real negative (damaged), and 600 synthetic/altered images from six generators.
Food-delivery/dine-out category photos can include non-food elements. Positive and negative
are author-provided review conditions, not refund decisions. Each source review and its
generated versions are grouped; exact decoded duplicates are removed, and close perceptual
hash matches are kept in one split. This is a conservative similarity check, not proof
that all related images are recognized.

## Reproduce on Windows
From the extracted project folder, with Python 3.12 and internet access:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe acquire_fraudbench.py
.venv\Scripts\python.exe audit_fraudbench.py
.venv\Scripts\python.exe split_fraudbench.py
.venv\Scripts\python.exe -m unittest
.venv\Scripts\python.exe train_fraudbench.py
```

The downloader is resumable and validates/decode-checks images and records their SHA256.
Plan for roughly 2 GB for images and additional package/model disk space. The scripts
choose CUDA if available in an installed CUDA-enabled PyTorch build or CPU otherwise.
The download and inference work without a Hugging Face account. No private customer data
is used. 

The split excludes wan2.7-image-pro from train/validation and tests it only with held-out
review groups. The frozen ImageNet ResNet18 extracts features, with a class-balanced logistic
regression head. Threshold is selected on validation alone with a 5% false-positive-rate
target; the resulting test false-positive rate can be higher. The model reports an image
signal only. Test metrics include performance by generator, genuine damaged photos,
dimensions-only diagnostic, and resize/JPEG-75 robustness. The uncalibrated classifier
score is not a probability of fraud or a reason to reject a refund.

```powershell
.venv\Scripts\python.exe infer_fraudbench.py C:\path\to\photo.jpg
```

Only load model files that you created or trust. Training and evaluation use the
benchmark's labels and pinned files. No real platform refund histories or validated
claim decisions are present. Further work: broaden generator coverage, matched real
customer photos, local edit detection, independent generator/source tests, behavioural
simulation and an explainable review workflow.

# Phase 3: Image-model comparison and domain-shift diagnostics

Run after Phase 2's full dataset acquisition, audit and group split.

```powershell
.venv\Scripts\python.exe optimize_fraudbench.py
.venv\Scripts\python.exe external_food101.py acquire
.venv\Scripts\python.exe external_food101.py evaluate
.venv\Scripts\python.exe augment_genuine.py acquire
.venv\Scripts\python.exe augment_genuine.py train
.venv\Scripts\python.exe cross_category_test.py acquire
.venv\Scripts\python.exe cross_category_test.py evaluate
.venv\Scripts\python.exe -m unittest
```

The default comparison uses frozen ResNet50, EfficientNet-B0 and ConvNeXt-Tiny
ImageNet embeddings, handcrafted local frequency and residual features, and feature fusion.
Both training and evaluation use a common RGB 320×320 raster and JPEG re-encoding.
Each training image also has a lower-quality JPEG view (quality 65 vs standard 90).
The class-balanced logistic regression head is trained on both views. Original dimensions,
EXIF and other file metadata are excluded from the inputs. StandardScaler is fitted only
on training vectors. The held-out review groups and generator from Phase 2 remain excluded
from fitting. Choose C and model by minimum validation recall across the two views under a
5% validation genuine-image false flag target, with mean validation AUROC as tie-breaker.
The previously explored test set is reused for comparative experiments; it is not a fresh
confirmatory evaluation. Resizing can itself leave resampling traces and distort aspect
ratio; common raster settings do not eliminate all confounders.

- Source for external genuine-photo check: https://huggingface.co/datasets/ethz/food101
  (ETH Zurich Food-101). A deterministic sample of 60 validation photographs was used
  only for diagnostics, and a separate 160-image training-split sample was added in a
  follow-up experiment (120 train and 40 development validation photos). Original images
  are not redistributed. Food-101 is a food photo benchmark, not a refund-claim dataset.
- The augmented head uses the same EfficientNet frozen backbone. Its validation threshold
  is selected against both FraudBench and the additional genuine development validation
  examples. Previous external and test results motivated this follow-up, so its comparisons
  are exploratory too.
- A separate deterministic held-out sample from FraudBench's Grocery & Gourmet Food
  category checks transfer to another transaction context. It was not used for fitting,
  selecting the model or threshold. It remains a small sample from the same dataset.

Run one-image inference with the augmented head:

```powershell
.venv\Scripts\python.exe infer_optimized.py path\to\image.jpg --artifacts outputs/augmented
.venv\Scripts\python.exe infer_optimized.py path\to\image.jpg --artifacts outputs/augmented --sensitivity outputs/local_sensitivity.png
```

The optional visualization perturbs a coarse grid of patches and measures the change
in the image score. It explains model sensitivity, with no validated pixel-level edit
annotations; it cannot identify where fraud occurred. Neither the model output nor the
heatmap proves a photo is manipulated or a refund is fraudulent. Keep a human review
workflow, and collect independently consented real complaint photos before deployment.
Only load your trusted joblib model files. Model weights are downloaded from torchvision
as needed. Raw datasets, downloaded pretrained weights, and feature caches are excluded
from the archive. Scripts regenerate these from their source.

# Phase 4: Duplicate evidence, behavioural profiles and claim-level risk fusion

## Included
- A SQLite research database with 100,000 simulated orders, 6,000 synthetic customers,
  180 simulated restaurants, 4,599 synthetic claims and adjudications; all IDs fictional.
- Customer and restaurant histories with lifetime and 90-day aggregates.
- SHA256 plus rotation/crop-aware perceptual and difference hashes, with a held-out
  duplicate-matching evaluation.
- Logistic regression, Random Forest and XGBoost comparisons, including early and late
  fusion of behavioural, image and duplicate evidence signals.
- Single-claim CLI integrated with the Phase 3 image model, with model explanations and
  an automatically persisted pending-review record. Claim scores are exploratory
  and must not approve, deny, suspend or penalize a real customer.
- Synthetic data exports for the upcoming web dashboard or Power BI.

## Quick demonstration (Windows PowerShell)
Install requirements from the archive. SQLite is included in Python.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item outputs\phase4\claimguard.sqlite outputs\phase4\demo.sqlite
.venv\Scripts\python.exe review_claim.py --db outputs\phase4\demo.sqlite --demo --photo C:\Users\YourName\Pictures\food.jpg
```

The demo submits your chosen image for two separate synthetic orders and verifies the duplicate
match. Use a fresh copy of the database each run. It performs actual model inference and
hash matching; it does not process a real refund. The image is not retained by the CLI;
only fingerprints and experimental model scores are stored. This local prototype has
no authentication or production security boundary. Do not upload identifying photos or deploy it publicly as-is.

For a single synthetic order, specify `--order-id`, `--amount-rupees`, `--reason` and
optionally `--photo` and Unix timestamp `--at` (default 2026-01-01 UTC + 60s,
just after the simulated history ends). Only one claim per order can be created.

## Reproduce behavioural training independently
The archive includes historical database and feature CSV, fitted model, numeric Phase 3
image-score pools and reports. To regenerate a fresh simulation without downloading the
full image dataset, use the bundled numeric score pools.

```powershell
.venv\Scripts\python.exe -m claimguard.simulate --db outputs\phase4\recreated.sqlite
.venv\Scripts\python.exe -m claimguard.features --db outputs\phase4\recreated.sqlite --out outputs\phase4\recreated_features.csv
.venv\Scripts\python.exe train_claim_risk.py --features outputs\phase4\recreated_features.csv --out outputs\phase4\recreated_risk
.venv\Scripts\python.exe export_analytics.py --db outputs\phase4\recreated.sqlite
.venv\Scripts\python.exe -m unittest
```

To repeat duplicate benchmarking, acquire the FraudBench dataset and reproduce the Phase 2
split, then run `python benchmark_duplicates.py`. No original images are redistributed.
Use the torchvision CPU package for the prototype or a CUDA-compatible PyTorch installation
for GPU training. This phase was tested with xgboost-cpu 3.4.1;
an equivalent standard xgboost installation can be used if that wheel is unavailable.

## Experimental setup and caveats
- Simulation latent factors create realistic variation but are excluded from feature columns.
  Image scores are sampled from separate Phase 3 split-specific pools conditional on
  simulated evidence authenticity. These are not real linked transaction histories.
  Duplicate events in the simulation are also generated probabilistically. Actual fingerprint
  matching is tested independently and connected during live demo submissions.
- Train/validation/test are chronological; the SQL histories only query earlier delivered orders,
  earlier submitted claims, and prior adjudications already available at submission time.
  Refund frequency alone is never used as a verdict. Restaurant/context features and prior
  confirmed valid complaints are included to distinguish possible genuine service problems.
- Select risk threshold from validation to target at most 5% false flags on simulated valid claims.
  Choose full-modality fusion models using validation recall and average precision.
  The unconstrained late-fusion ablation set image weight to zero; keep it as a comparison
  and require all three evidence streams for the requested fusion engine. Test metrics on these
  simulated splits are exploratory, and the choice of full-modality requirement is a design
  decision. Scores are uncalibrated and should be understood as review-priority signals.
- A duplicate is a similarity signal. The matching probe set tests normal photo transformations,
  and results are not a guarantee of robustness to all edits. The benchmark is small and its
  pair counts are correlated. The image provenance model from Phase 3 remains weak under
  category shift. No actual localized edit masks are available.
- No actual customer history, fraud labels or platform integration are included. Further work
  requires production-grade identity/access management, privacy/retention design, validated
  models, authorized linked claims, calibrated operational thresholds, reviewer feedback,
  fairness evaluation and a human appeal/review process.

## Phase 5 — local full-stack portal

The prebuilt React UI, FastAPI backend, SQLite historical seed, trained classifiers and
fusion model are included. No real delivery accounts, transactions or payments are connected.
All customer and restaurant profiles represent fictional histories. **The image model is an
experimental review signal**, not proof that a photo is synthetic. A reviewer must manually
record every decision.

### Run on Windows (Python 3.12 recommended)

1. Extract the entire ZIP into a folder.
2. Double-click `START_CLAIMGUARD.bat`. On first run it installs Python dependencies
   in a local virtual environment and opens the app after startup.
3. Open http://127.0.0.1:8000 if the browser does not open automatically.

Alternative (from the extracted project root, with Python 3.12):
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe start_claimguard.py --open-browser
```

macOS / Linux:
```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python start_claimguard.py --open-browser
```

The first image upload requires internet access to download the official EfficientNet-B0
weights via torchvision if they are not already cached. Trained project classifier weights
(joblib) are already included. Use only trusted model artifacts. The frontend is prebuilt,
so Node.js is not required to run it. To edit and rebuild the frontend, use Node 20.19+ or
22.12+, then run `npm ci && npm run build` in `portal/frontend`.

### Demo walkthrough

All three accounts use password `ClaimGuard!2026`. The login page offers one-click account
selection. These are intentionally shared fictional demonstration credentials, not production
authentication.

- Sign in as **customer1** or **customer2**, open My orders, select an unclaimed order,
  request a refund, choose a valid reason, and optionally upload an image.
- Sign out and sign in as **reviewer**. Open the review inbox, select the new claim,
  inspect evidence, image score, duplicate matches, live risk components and prior history.
- Request further evidence or approve/decline a simulated refund with a written review
  note. Evidence requests can be answered by the owning customer. The claim then returns
  to the review queue for manual decision.
- Upload the same image on two different eligible orders to see a fingerprint match on
  the later submission. Use only photos you own or are authorized to use.
- Customer and restaurant profiles show prior claims, confirmed historical outcomes and
  recorded refund totals. A review score is a claim-level signal, not a permanent personal
  trust rating.

### Storage and validation

At startup the app copies the included historical seed (`outputs/phase4/claimguard.sqlite`)
to `outputs/portal/claimguard_web.sqlite` and creates six fictional queued submissions.
All new evidence, sessions, snapshots and review outcomes stay in the separate local DB.
To reset the demo, stop the server and remove only the portal DB and its SQLite sidecar
files. The seed remains unchanged. Raw evidence bytes are used temporarily for inference;
normalized JPEG previews, hashes, and review records persist locally.

Run `python -m unittest test_portal -v` to exercise the actual API and models on a temporary
database, including authentication, ownership, claim creation, duplicate detection,
evidence request/resubmission, decisions, invalid upload/amount validation, and persistence.
The tests generate random image fixtures and do not require raw benchmark photos.
See `outputs/phase5/RESULTS.md` for validation scope.

**Security and deployment:** bind to localhost only. This is a research demo using public
demo passwords, HTTP and SQLite; it is not production-ready and must not process real
customer evidence or make automatic refund decisions. More representative data, model
calibration, a privacy/retention policy, rate limiting, real account management, HTTPS,
monitoring, and a larger prospective validation are required for deployment.
