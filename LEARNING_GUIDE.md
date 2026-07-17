# Computer vision theory mapped to this project

## 1. Image as a tensor

A grayscale NEU image is roughly a matrix with shape `(height, width)`. OpenCV normally returns
a colour image with shape `(height, width, channels)` in BGR order. A neural network later uses
a batch tensor shaped approximately `(batch, channels, height, width)`.

Compared with tabular ML, neighbouring pixel positions matter. Convolution exploits local
structure by sliding learned filters across the image.

## 2. Convolution

A convolutional filter is a small matrix of learned weights. It computes weighted local sums.
Early layers learn edges and texture; deeper layers combine these into defect patterns. Weight
sharing makes the same detector useful at different image positions and reduces parameters.

Output size for a simple convolution is:

`floor((input + 2*padding - kernel_size) / stride) + 1`

Stride reduces spatial resolution. Padding controls whether border information is retained.

## 3. Classification versus detection

Classification predicts one distribution such as `P(scratches | image)`. Detection predicts a
variable set of objects. Each prediction contains a class probability and coordinates. This
makes matching predictions to true boxes part of evaluation.

## 4. YOLO's one-stage idea

YOLO predicts locations and classes in one forward pass. Two-stage detectors first propose
regions and then classify them. One-stage models are generally attractive for real-time
inspection because latency is lower.

YOLOv8 conceptually has:

- **Backbone:** extracts hierarchical visual features.
- **Neck:** combines fine and coarse scales so small and large defects can be detected.
- **Head:** predicts class scores and box geometry.

## 5. Transfer learning

The pretrained checkpoint already recognizes generic edges, corners and textures from a large
dataset. Fine-tuning updates those features for steel defects. With only about 1,800 images,
transfer learning is safer than random initialization.

## 6. Bounding-box formats

Pascal VOC uses pixel corners. YOLO uses normalized centre/size. Normalization makes labels
independent of a specific resolution. The converter's formula is implemented and unit-tested in
`vision/bounding_boxes.py`.

## 7. IoU

Intersection over Union is overlap area divided by union area. IoU 1 means perfect overlap; 0
means none. During evaluation, a prediction usually needs the correct class and enough IoU to
be a true positive.

## 8. Confidence and NMS

Confidence controls whether a candidate prediction is kept. Lower thresholds improve recall but
increase false positives. Non-Maximum Suppression removes repeated boxes for the same object by
comparing overlap. Its IoU threshold is not the same as the evaluation IoU threshold.

## 9. Precision, recall and F1

`precision = TP / (TP + FP)` answers: among alarms, how many were real?

`recall = TP / (TP + FN)` answers: among real defects, how many were found?

`F1` is their harmonic mean. In safety or high-cost manufacturing, false negatives may be more
expensive, so threshold selection can intentionally favour recall.

## 10. Average Precision and mAP

Changing the confidence threshold produces a precision-recall curve. AP summarizes the area
under that curve for one class. mAP averages AP across classes. `mAP50` evaluates IoU 0.50;
`mAP50-95` averages multiple thresholds from 0.50 to 0.95 and rewards tighter localization.

## 11. Why 416 versus 640 matters

Larger input retains more small-defect detail but increases GPU memory and latency roughly with
the number of pixels. The correct choice is a Pareto decision among recall, mAP, latency and
hardware cost.

## 12. Data augmentation

Augmentation injects known invariances. Small rotations model camera variation. Brightness
changes model illumination. Unrealistic geometry changes the underlying manufacturing process
and can hurt. Bounding boxes must be transformed together with pixels.

## 13. Overfitting diagnosis

If training loss falls while validation mAP stops improving, the model is memorizing. Responses
include stronger but realistic augmentation, smaller model, early stopping, regularization or
more diverse real data. Do not tune on the test set.

## 14. OpenCV preprocessing

- CLAHE improves local contrast.
- Gaussian blur removes noise but may remove thin scratches.
- Median blur targets impulse noise.
- Bilateral filtering preserves edges better but is slower.
- Canny produces an edge map and is useful for analysis, not automatically as YOLO input.
- Morphology edits binary masks, mainly useful in classical CV or segmentation postprocessing.

## 15. Error analysis

Metrics say how much; error analysis says why. Group failures into false positives, false
negatives, class confusion, small boxes, low contrast, blur and poor localization. Every model
change should target a measured failure mode.

## 16. Drift

Input drift can appear as changes in brightness, blur, resolution or texture statistics.
Prediction drift appears as changing class frequencies or confidence. Neither proves concept
drift. Concept drift requires ground truth showing the image-to-label relationship changed.

## 17. Latency percentiles

Mean latency hides tail behaviour. P95 means 95% of requests finish at or below that time; P99
captures rarer slow cases. Warm-up is necessary because first inference may include model and
kernel initialization.

## 18. MLOps mapping

Dataset version + config + code commit + checkpoint + metrics form one reproducible experiment.
MLflow stores these relationships. CI validates code without downloading the full dataset.
Deployment loads the model once, exposes readiness, validates files and records latency.
