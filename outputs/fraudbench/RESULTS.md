# ClaimGuard AI | FraudBench experiment 01

## Dataset

- 800 verified images from the official FraudBench Delivery, Pickup & Dine-Out subset.
- 200 genuine photos (100 positive / 100 negative) and 600 AI-altered images.
- 141 source review groups. The exact pixel hashes were all unique.
- Train 392, validation 170, test 157; 81 images excluded to keep wan2.7-image-pro out of training and validation.
- Test contains 43 real and 114 AI-altered images (19 per generator).
- Source: https://huggingface.co/datasets/TristanYan/FraudBench
- Paper: https://arxiv.org/abs/2605.08820
- Dataset license: CC BY-NC-SA 4.0. No raw images included.

## Results

The model uses frozen ResNet18 vision features and a class-balanced logistic regression head.
Training and inference ran on CPU. The stricter threshold was selected using validation photos only.

| Evaluation | AUROC | AI-altered recall | Genuine false flag rate |
|---|---:|---:|---:|
| Default threshold 0.5 | 0.716 | 49.1% | 18.6% |
| Validation-selected threshold 0.9974 | 0.716 | 11.4% | 4.7% |
| Same threshold, resized JPEG-75 test | 0.721 | 8.8% | 2.3% |
| Dimensions-only diagnostic at 0.5 | 0.833 | 83.3% | 0.0% |

The stricter setting detected 13 of 114 altered images, missed 101, and flagged 2 of 43 genuine images.
Unseen generator wan2.7-image-pro: 2 of 19 altered examples flagged.
These results are for a small research benchmark, not a validated refund decision system.

## Main finding

Dimensions alone discriminate strongly on this release. Median genuine image resolution
is 1440 × 1920, while the altered class has median dimensions 941 × 1184. Therefore raw
image format and processing differences may create a dataset shortcut. The visual baseline
also misses many altered images despite conservative false-positive control. Its output
is an uncalibrated image-review signal.

## Next experiment

Train after class-independent resizing and JPEG augmentation, compare against raw-image
and dimensions-only baselines, and evaluate additional forensic models under the same
held-out review/generator protocol. Acquire independently collected real food photos and
additional permitted generated images before drawing deployment conclusions.
