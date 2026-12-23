# ClaimGuard AI | Phase 3 — optimization experiments

## Protocol

Same 392 train, 170 validation and 157 test FraudBench records, with 81 additional records excluded to hold out a generator. Frozen feature extraction and class-balanced logistic regression. RGB and common 320×320 JPEG normalization at quality 90, plus quality 65 stress view. Candidate and threshold chosen on validation only. The test data was previously explored, so comparisons are exploratory.

## Model comparison (standard test view)

| Model | Validation recall (worst view) | Test AUROC | AI-altered recall | Genuine false flags |
|---|---:|---:|---:|---:|
| frequency | 10.4% | 0.695 | 7.9% | 0.0% |
| resnet50 | 30.4% | 0.771 | 26.3% | 4.7% |
| efficientnet_b0 | 40.8% | 0.715 | 31.6% | 7.0% |
| convnext_tiny | 28.8% | 0.707 | 28.9% | 11.6% |
| resnet50_frequency | 25.6% | 0.772 | 24.6% | 4.7% |
| efficientnet_b0_frequency | 38.4% | 0.781 | 50.0% | 14.0% |
| convnext_tiny_frequency | 26.4% | 0.755 | 36.0% | 4.7% |
| all_features | 32.8% | 0.768 | 32.5% | 2.3% |

Validation-selected candidate: **efficientnet_b0**. The all-feature fusion has attractive exploratory test metrics but it was not selected by the prespecified validation rule.

## Additional genuine-photo experiment

160 separate Food-101 training-split images were downloaded (120 training and 40 validation). A separate 60-image Food-101 validation-split sample was used for diagnostics. A common threshold was chosen to control false flags across both genuine validation sources and both qualities.

| Model | FraudBench altered recall | FraudBench genuine false flag rate | External Food-101 genuine false flags |
|---|---:|---:|---:|
| Optimized EfficientNet | 31.6% | 7.0% | 15/60 |
| Genuine-augmented EfficientNet | 34.2% | 9.3% | 1/60 |

Augmented head test AUROC 0.679. It flagged 39 of 114 altered images, missed 75, flagged 4 of 43 genuine photos, and identified 6 of 19 unseen-generator images. The JPEG-65 stress view detected 39 of 114, also flagging four genuine photos. External genuine photo false flags decreased from 15/60 to 1/60. Because the previous external result motivated this follow-up, this is an exploratory comparison, not a confirmatory estimate.

## Locked category check

Grocery & Gourmet Food: 76 images, 40 genuine and 36 altered. AUROC 0.653; detected 2 of 36 altered images and flagged 1 of 40 genuine. None of the 6 unseen-generator examples were flagged. The model transfers poorly to this held-out transaction category.

## Conclusion

The optimization improved altered-image recall on the original benchmark at a cost of higher genuine-photo false flags. Additional diverse real photos reduced the Food-101 false flag rate but did not solve generalization to another claim category. No detector is ready to approve or deny refunds. Retain the augmented model as an experimental review signal. Next: expand independently sourced genuine complaint and authorized altered image examples, test purpose-trained forgery detectors and local region annotations, and keep a genuinely new test set.

All six unit tests pass, including split isolation, duplicate handling, normalization, threshold tie handling and cutoff validation. Single-image inference and optional occlusion-sensitivity visualization were executed successfully. The visualization is not a trained edit localization model.

Sources: https://huggingface.co/datasets/TristanYan/FraudBench (CC BY-NC-SA 4.0), https://arxiv.org/abs/2605.08820, https://huggingface.co/datasets/ethz/food101. No raw benchmark images are redistributed. All training and inference ran on CPU.
