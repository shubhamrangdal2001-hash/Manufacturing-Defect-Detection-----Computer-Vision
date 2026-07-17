# Decision log

## 1. Detection instead of classification

The business question is not only “which defect exists?” but also “where is it?”. Object
detection supplies a class and rectangle. Classification is simpler, but cannot localize or
count multiple defects.

## 2. Real annotations only

The conversion script requires XML boxes. Creating one full-image box from a folder label would
teach YOLO that the entire steel image is the defect, producing misleading metrics and a weak
interview project.

## 3. YOLOv8n baseline

The local target hardware has 4 GB VRAM and 8 GB RAM. YOLOv8n at 416 px and batch 4 is a
reliable baseline. YOLOv8s is the next experiment. YOLOv8m is optional and likely needs cloud
GPU or smaller batches.

## 4. Preserve raw data

`data/raw` is immutable. The converter writes a separate YOLO dataset. This gives lineage,
repeatability and a safe rollback when conversion logic changes.

## 5. 70/15/15 split with fixed seed

Training learns weights, validation selects decisions, and test estimates final generalization.
The fixed seed makes comparisons fair. Duplicate images must not cross split boundaries.

## 6. Conservative augmentation

Steel textures are orientation-sensitive in some deployments. We use mild rotation, translation,
scale, horizontal flip and brightness variation. Vertical flip, heavy perspective, MixUp and
strong blur are disabled initially because they may create physically unrealistic samples.

## 7. Do not default to CLAHE

CLAHE can reveal low-contrast texture but can amplify noise. It is an ablation experiment, not
an automatic improvement. Keep it only when class-wise validation metrics and errors improve.

## 8. mAP50-95 over accuracy

A detector must classify and localize. mAP50-95 evaluates boxes at several IoU thresholds and
is stricter than mAP50. Recall is especially important when missed defects are costly.

## 9. Separate readiness from liveness

`/health` shows the API process is alive. `/ready` shows a trained model is loaded. This prevents
a load balancer from routing production traffic to a process that cannot infer.

## 10. Honest portfolio reporting

The included ZIP contains code and tests, not trained weights or fabricated metrics. Real values
must come from your executed Kaggle training and saved reports.
