# ClaimGuard AI | Phase 4 results

## Synthetic marketplace

100,000 orders, 6,000 customers, 180 restaurants and 4,599 claims. 618 claims carry simulation fraud labels. No real customer records.

## Duplicate match benchmark

Validation-selected distance threshold 11, 29 genuine-photo test review groups.
Test: 131/145 duplicate pairs detected (90.3%); 0/4060 unrelated pairs flagged. The validation and test use different compression/crop conditions, and pair counts are correlated.

| Variant | Matched | Total |
|---|---:|---:|
| brightness_adjusted | 29 | 29 |
| cropped | 15 | 29 |
| exact | 29 | 29 |
| jpeg_resize | 29 | 29 |
| rotated | 29 | 29 |

## Chronological simulation model comparison

| Model | Test AUROC | Recall at validation-selected threshold | Valid claim false flag rate | Test average precision |
|---|---:|---:|---:|---:|
| image_only | 0.528 | 13.1% | 6.8% | 0.193 |
| duplicate_only | 0.556 | 12.1% | 1.0% | 0.215 |
| behavior_logistic | 0.807 | 29.0% | 2.6% | 0.470 |
| behavior_xgboost | 0.804 | 27.1% | 2.1% | 0.469 |
| early_fusion_logistic | 0.771 | 39.3% | 5.7% | 0.457 |
| early_fusion_random_forest | 0.773 | 27.1% | 6.4% | 0.376 |
| early_fusion_xgboost | 0.773 | 29.0% | 7.0% | 0.364 |
| late_fusion_ablation | 0.819 | 30.8% | 2.7% | 0.496 |
| late_fusion | 0.806 | 30.8% | 3.4% | 0.507 |

Selected full-modality model: **late_fusion** with weights [0.5, 0.25, 0.25], interpreted as behaviour, image and duplicate scores respectively. On 809 synthetic test claims, 33 simulated frauds were flagged, 74 missed, and 24 legitimate claims flagged. The unconstrained ablation selected no image contribution, reflecting the weak image detector. The full-modality model was selected for the user's requested architecture using validation, not test metrics.

## Integrated review demo

Real benchmark photo, two separate fictional orders. Actual Phase 3 image score and actual duplicate matching, combined with simulated profile features. Both submissions persisted in a demo copy as pending review. Original seed database remains clean.

| Submission | Image score | Risk review score | Duplicate matches |
|---|---:|---:|---:|
| 1 | 0.957 | 0.701 | 0 |
| 2 | 0.957 | 0.811 | 1 |

## Verification

All 10 automated tests passed. SQLite integrity check returned ok and no foreign-key violations. Profile CSVs were generated for all 6,000 fictional customers and 180 fictional restaurants.

## Limitations

Transaction records and fraud relationships are simulated; image scores are resampled from benchmark pools and duplicate events are simulated for fusion training. The duplicate module is separately tested on real benchmark images. Model AUC/rates here measure a synthetic scenario, not actual Swiggy/Zomato performance. The image detector remains exploratory. No refund is approved or denied by the software.
