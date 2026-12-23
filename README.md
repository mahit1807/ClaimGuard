# ClaimGuard AI
**Human-reviewed multimodal refund investigation for food-delivery marketplaces**

ClaimGuard is an academic full-stack prototype for a real marketplace problem: a photo attached to a refund request can be authentic, manipulated, or reused from an earlier order. Image provenance alone cannot establish whether a customer deserves a refund. ClaimGuard combines image signals, duplicate evidence and point-in-time transaction history to prioritize human investigation.

> Research demo only. The marketplace and claim outcomes are simulated, the image models are weak under distribution shift, and no payment is made. Not affiliated with any food-delivery platform.

![Reviewer dashboard](outputs/phase5/review_overview.png)

## Run the demo

**Windows (Python 3.12):** extract the release and double-click `START_CLAIMGUARD.bat`. This creates a virtual environment, installs dependencies and opens the local app. The first uncached image inference downloads official EfficientNet-B0 weights. Node.js is not needed when using the prebuilt release.

Manual setup (Windows PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe start_claimguard.py --open-browser
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python start_claimguard.py --open-browser
```

If cloning source rather than extracting the release, first run `npm ci && npm run build` from `portal/frontend` (Node.js 22 recommended).

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). These are fictional public demo credentials:

| Username | Role | Password |
|---|---|---|
| reviewer | Investigator | ClaimGuard!2026 |
| customer1 | Customer | ClaimGuard!2026 |
| customer2 | Customer | ClaimGuard!2026 |

**Try it:** sign in as customer1, select an unclaimed order, attach an image you have permission to use and submit. Sign in as customer2 and attach that same image to another order. Sign in as reviewer, open the second claim, inspect prior evidence and risk signals, request additional evidence or record a simulated decision. Never upload real personal/customer records.

## System architecture

```mermaid
flowchart LR
    C[Customer portal] --> API[FastAPI]
    R[Reviewer portal] <--> API
    API --> DB[(SQLite: orders, claims, review audit)]
    API --> IMG[Image feature extraction and classifier]
    API --> DUP[SHA-256 + perceptual fingerprints]
    DB --> HIST[Point-in-time SQL profile features]
    IMG --> FUS[Late fusion: image + duplicate + behavior]
    DUP --> FUS
    HIST --> FUS
    FUS --> Q[Review score + model explanations]
    Q --> R
    R --> H[Human decision with written note]
    H --> DB
```

| Layer | Implementation |
|---|---|
| Frontend | React, Vite, responsive reviewer and customer workspaces |
| Backend | FastAPI, role-based local sessions, validated upload and state transitions |
| Image | Frozen EfficientNet-B0 embedding + logistic regression; uniform RGB/JPEG preprocessing |
| Evidence matching | SHA-256 exact-file/pixel identity, rotation/crop-aware perceptual pHash/dHash |
| Historical features | SQL/Pandas, point-in-time customer and restaurant aggregates with smoothed rates |
| Fusion | Behavioural XGBoost and logistic image/duplicate components, 50/25/25 convex weights |
| Database | SQLite, 100,000 fictional orders, 6,000 customers, 180 restaurants, 4,599 simulated claims |
| Reproducibility | Pinned FraudBench revision, grouped splits, held-out generator, benchmark scripts, regression tests |

### Main workflows

- Submit a claim only for an order owned by the customer, optionally attaching a supported image.
- Investigate the current image and earlier matching previews, model contributions, customer and restaurant history.
- Sort pending claims by review score or newest first; use a score as an advisory signal rather than an automatic rejection.
- Request a new evidence image, retain both analysis runs and evidence previews, then approve or decline manually with an audit note.
- Read experimental model comparisons on the reviewer Model evaluation page. The **incumbent** remains active; the Phase 6 candidate is research-only.

[Duplicate investigation screenshot](outputs/phase6/screenshots/duplicate_investigation.png) · [Model evaluation screenshot](outputs/phase6/screenshots/model_evaluation.png) · [Retained analysis history](outputs/phase6/screenshots/analysis_history.png)

## Evaluation: what was actually measured

The numbers are experimental, not production fraud detection or refund savings.

| Measurement | Result |
|---|---:|
| Duplicate matching, controlled transformed-pair test | 131/145 (90.3%) matched |
| Unrelated comparisons in that duplicate test | 0/4,060 false matches |
| Selected fusion AUROC (chronological **synthetic** claim test) | 0.806 |
| Fusion recall at validation-selected threshold (synthetic) | 30.8% |
| Fusion valid-claim false flags (synthetic) | 3.4% |

### Image experiment

The Phase 6 candidate combines EfficientNet-B0, ResNet50, ConvNeXt-Tiny and 494 handcrafted frequency/texture features. A class-balanced logistic head was selected using fixed validation groups and false-flag constraints across genuine domains and JPEG qualities.

| Dataset / measure | Incumbent | Phase 6 candidate |
|---|---:|---:|
| Worst-view validation recall | 38.4% | 44.0% |
| Delivery test AUROC (reused, exploratory) | .679 | .745 |
| Delivery test recall (standard JPEG) | 34.2% | 42.1% |
| Delivery genuine false flags (standard JPEG) | 9.3% | 4.7% |
| Delivery genuine false flags (compressed stress) | 9.3% | 11.6% |
| Genuine Food-101 external false flags (60 photos, standard JPEG) | 1/60 | 0/60 |
| Fresh hotel-category AUROC (88 images, same benchmark) | .641 | .609 |
| Fresh hotel-category recall | 2/48 (4.2%) | 1/48 (2.1%) |

The new candidate improved in-domain exploratory results but degraded cross-category generalization, including very low recall. It was **not promoted**. Changing the input score would also require retraining/re-evaluating fusion against the new image-score distribution. See [Model card](docs/MODEL_CARD.md) and [Phase 6 results](outputs/phase6/RESULTS.md).

## Repository map

```text
portal/                 FastAPI API, inference workflow, SQLite persistence
portal/frontend/        React source and prebuilt release UI
claimguard/             Simulation, SQL features, duplicate matching, risk fusion
outputs/augmented/      Active image classifier and model evaluation
outputs/phase4/         Synthetic seed DB, trained fusion model, analytics
outputs/phase6/         New experimental model, reports, benchmark and screenshots
docs/                   Architecture, model card, interview and deployment guides
test_*.py               Automated regression/integration tests
```

## Deployment and validation

The app binds to localhost by default. Optional container setup:

```bash
docker compose up --build
```

Docker Compose publishes the port only on 127.0.0.1 and stores the live DB in a named volume. The Docker files and GitHub workflow are prepared, not verified on Docker or GitHub runners in this environment. **Do not publicly host this shared-password demo.** See [Deployment guide](docs/DEPLOYMENT.md).

```bash
python -m unittest test_pipeline test_fraudbench test_optimize_fraudbench test_claimguard_phase4 test_portal -v
```

All 11 tests and a headless Chromium end-to-end workflow passed in the development environment. A small 15-upload local benchmark measured 36.7 ms warm median and 44.6 ms warm p95 on 250×200 generated fixtures (not a production latency claim). These tests create temporary databases and generated image fixtures; they do not require benchmark image files. The initial EfficientNet weights must be cached or downloaded. Use only trusted model artifacts (joblib files execute code on load).

## Data provenance and research boundaries

- [FraudBench public dataset](https://huggingface.co/datasets/TristanYan/FraudBench), pinned revision `27d94c1a4c4b087845f8a8e916473cdd6a5c6011`; [paper](https://arxiv.org/abs/2605.08820). Underlying dataset license: CC BY-NC-SA 4.0 per original project records. Respect the source terms and do not use these research-derived assets commercially without appropriate rights.
- [Food-101](https://huggingface.co/datasets/ethz/food101) was used as additional genuine-photo development and diagnostic data. No original images or review texts are bundled.
- [FoodSynthetics](https://github.com/xjken/FoodSynthetics) public preview grids were used only in the initial pipeline check. The full private archive was not used.
- All orders, histories, identities, and financial records in the shipped database are generated, not taken from any actual platform.

No commercial or open-source license is declared for the application code here; review rights and dataset terms before publishing. [Development history and training commands](docs/DEVELOPMENT_HISTORY.md) · [Interview walkthrough](docs/INTERVIEW_GUIDE.md) · [Deployment](docs/DEPLOYMENT.md)
