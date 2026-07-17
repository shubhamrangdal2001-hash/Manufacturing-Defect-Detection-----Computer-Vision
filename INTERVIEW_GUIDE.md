# Computer Vision Interview Guide — 60 Questions

## 1. What is computer vision?
**Short answer:** It enables systems to extract useful information from images or video.

**Technical answer:** It combines image formation, preprocessing, representation learning and task-specific prediction.

**Project example:** Here it converts steel images into localized defect labels.

## 2. Classification vs object detection?
**Short answer:** Classification labels an image; detection labels and localizes objects.

**Technical answer:** Detection predicts a variable set of classes and bounding boxes and needs matching plus IoU-aware metrics.

**Project example:** We choose detection because a factory engineer needs the defect location.

## 3. Why YOLO?
**Short answer:** YOLO is a fast one-stage detector suited to real-time inspection.

**Technical answer:** It predicts class and localization outputs in one network pass, reducing serving latency versus proposal-based pipelines.

**Project example:** It supports webcam, API and batch use in this project.

## 4. What is a one-stage detector?
**Short answer:** It predicts objects directly without a separate proposal stage.

**Technical answer:** Dense features feed detection heads that jointly estimate classes and boxes across scales.

**Project example:** YOLOv8 is our one-stage baseline.

## 5. One-stage vs two-stage detectors?
**Short answer:** One-stage is usually faster; two-stage may offer stronger localization in some settings.

**Technical answer:** Two-stage systems generate candidate regions then classify/refine them, adding compute and latency.

**Project example:** We prioritize a real-time production trade-off.

## 6. What are backbone, neck and head?
**Short answer:** Backbone extracts features, neck fuses scales, head predicts boxes and classes.

**Technical answer:** The hierarchy preserves semantic and spatial information at multiple resolutions.

**Project example:** Small scratches depend on fine-scale features carried through the neck.

## 7. What is transfer learning?
**Short answer:** It fine-tunes knowledge learned on a larger dataset.

**Technical answer:** Generic visual filters initialize optimization near a useful solution and reduce data and compute needs.

**Project example:** We start from pretrained YOLO weights because NEU is small.

## 8. Why not train from scratch?
**Short answer:** The dataset is too small for reliable random initialization.

**Technical answer:** Training from scratch increases sample complexity, convergence time and overfitting risk.

**Project example:** Pretraining gives robust edge and texture features.

## 9. What is a bounding box?
**Short answer:** A rectangle approximating an object's location.

**Technical answer:** Axis-aligned boxes encode spatial extent but cannot represent exact irregular boundaries.

**Project example:** Each defect XML object is converted to one YOLO box.

## 10. Pascal VOC vs YOLO format?
**Short answer:** VOC uses pixel corners; YOLO uses normalized centre and size.

**Technical answer:** VOC is xmin/ymin/xmax/ymax, while YOLO stores class, xc, yc, width and height in relative coordinates.

**Project example:** Our converter implements and tests this transformation.

## 11. What is IoU?
**Short answer:** Overlap divided by union between predicted and true boxes.

**Technical answer:** IoU evaluates localization independent of raw image size and is used for matching and suppression.

**Project example:** A correct class with poor overlap can still be a false positive.

## 12. What is confidence threshold?
**Short answer:** The minimum score required to keep a prediction.

**Technical answer:** Lowering it raises sensitivity and usually both recall and false positives.

**Project example:** Manufacturing cost determines the final threshold.

## 13. What is NMS?
**Short answer:** It removes repeated boxes for the same object.

**Technical answer:** Predictions are score-sorted and highly overlapping lower-score candidates are suppressed.

**Project example:** It prevents one scratch from becoming several alarms.

## 14. NMS IoU vs evaluation IoU?
**Short answer:** NMS IoU removes duplicates; evaluation IoU decides correctness.

**Technical answer:** They act at different pipeline stages and should not be interpreted as one parameter.

**Project example:** We tune inference NMS separately from mAP evaluation thresholds.

## 15. Define precision.
**Short answer:** Among predicted defects, the fraction that are correct.

**Technical answer:** Precision is TP divided by TP plus FP and reflects alarm quality.

**Project example:** Low precision causes unnecessary manual inspections.

## 16. Define recall.
**Short answer:** Among true defects, the fraction detected.

**Technical answer:** Recall is TP divided by TP plus FN and reflects miss rate.

**Project example:** Low recall can allow defective steel to pass.

## 17. What is F1?
**Short answer:** The harmonic mean of precision and recall.

**Technical answer:** It balances both but still hides class and cost differences.

**Project example:** We use it for threshold analysis, not as the only business metric.

## 18. What is Average Precision?
**Short answer:** Area under a class's precision-recall curve.

**Technical answer:** AP summarizes performance across confidence thresholds after IoU-based matching.

**Project example:** We inspect AP for each defect class.

## 19. What is mAP?
**Short answer:** Mean AP across classes.

**Technical answer:** It averages class-level detection quality and can mask weak minority or difficult classes.

**Project example:** We report both overall and per-class values.

## 20. mAP50 vs mAP50-95?
**Short answer:** mAP50 is lenient; mAP50-95 rewards tighter boxes.

**Technical answer:** The latter averages AP over IoU thresholds 0.50 through 0.95.

**Project example:** A large gap suggests localization needs improvement.

## 21. Why accuracy is insufficient?
**Short answer:** Detection has localization and variable object counts.

**Technical answer:** Image accuracy ignores duplicate detections, missed objects and box quality.

**Project example:** We use precision, recall and mAP instead.

## 22. What is data leakage?
**Short answer:** Information from validation/test influences training.

**Technical answer:** Duplicates, preprocessing fit on all data or test-driven tuning create optimistic estimates.

**Project example:** Our split is generated once and test remains untouched.

## 23. Why stratify the split?
**Short answer:** To preserve class proportions across subsets.

**Technical answer:** Without stratification, small validation/test sets can underrepresent a defect class.

**Project example:** We stratify by each image's primary defect class.

## 24. Why keep raw data immutable?
**Short answer:** It protects source truth and reproducibility.

**Technical answer:** Derived formats can be regenerated and audited when conversion logic changes.

**Project example:** Raw Kaggle extraction stays separate from YOLO output.

## 25. How do you detect corrupted images?
**Short answer:** Try decoding every file and flag failures.

**Technical answer:** File existence is insufficient because headers or byte streams may be damaged.

**Project example:** OpenCV decoding is a dataset quality gate.

## 26. How do you detect duplicate images?
**Short answer:** Use exact hashes and optionally perceptual hashes.

**Technical answer:** Duplicates across splits inflate generalization estimates even when filenames differ.

**Project example:** The validator computes SHA-256 groups before modelling.

## 27. What is class imbalance?
**Short answer:** Some classes have fewer examples or objects.

**Technical answer:** It biases optimization and makes aggregate metrics dominated by common classes.

**Project example:** We inspect object counts and per-class AP.

## 28. What is augmentation?
**Short answer:** Label-preserving transformation that increases training variation.

**Technical answer:** It encodes expected invariances and acts as regularization while transforming boxes consistently.

**Project example:** We use mild geometry and brightness variation.

## 29. Why avoid unrealistic augmentation?
**Short answer:** It teaches patterns that cannot occur in production.

**Technical answer:** Invalid invariances shift training away from the true data-generating process.

**Project example:** Heavy perspective or blur may destroy thin steel defects.

## 30. What is Mosaic augmentation?
**Short answer:** It combines several images into one training canvas.

**Technical answer:** It increases context and scale diversity but can create unnatural boundaries.

**Project example:** We start at moderate probability and validate its effect.

## 31. What is MixUp?
**Short answer:** It blends two images and labels.

**Technical answer:** It regularizes decision boundaries but may produce unrealistic industrial textures.

**Project example:** It is disabled in the baseline.

## 32. What is letterboxing?
**Short answer:** Resize while keeping aspect ratio, then pad.

**Technical answer:** It avoids geometric distortion and requires coordinate mapping through scale and padding.

**Project example:** Our preprocessing module returns both values.

## 33. Why normalize images?
**Short answer:** To place inputs in a stable numeric range.

**Technical answer:** Stable scales improve optimization and match pretrained model expectations.

**Project example:** Ultralytics handles its expected input normalization.

## 34. What is CLAHE?
**Short answer:** Local contrast enhancement with clipping.

**Technical answer:** It equalizes small regions while limiting noise amplification.

**Project example:** We test it as an ablation rather than defaulting to it.

## 35. What is Gaussian blur?
**Short answer:** A weighted smoothing filter for Gaussian-like noise.

**Technical answer:** It suppresses high-frequency content, including potentially useful thin edges.

**Project example:** We avoid strong blur on scratches.

## 36. What is median blur?
**Short answer:** A nonlinear filter effective for impulse noise.

**Technical answer:** It replaces each pixel by a neighbourhood median and often preserves edges better.

**Project example:** It is available for controlled preprocessing experiments.

## 37. What is bilateral filtering?
**Short answer:** Edge-preserving smoothing using spatial and intensity similarity.

**Technical answer:** It is computationally heavier than Gaussian blur but reduces cross-edge averaging.

**Project example:** It may help noisy textures if latency permits.

## 38. What is Canny edge detection?
**Short answer:** A classical multi-stage edge detector.

**Technical answer:** It smooths, computes gradients, applies non-maximum suppression and hysteresis thresholds.

**Project example:** We use edge density for analysis, not as automatic YOLO input.

## 39. What are morphological operations?
**Short answer:** Shape operations on binary masks.

**Technical answer:** Erosion/dilation compose opening for noise removal and closing for hole filling.

**Project example:** They are more relevant to masks or classical CV postprocessing.

## 40. How do you detect blur?
**Short answer:** Use a focus score such as Laplacian variance.

**Technical answer:** Low high-frequency response can indicate blur, but thresholds are domain-dependent.

**Project example:** We compare incoming values with the training reference distribution.

## 41. What is overfitting?
**Short answer:** Strong training performance but weak unseen-data performance.

**Technical answer:** The model learns sample-specific noise rather than general defect structure.

**Project example:** We monitor validation mAP and use early stopping.

## 42. How do you reduce overfitting?
**Short answer:** Use realistic augmentation, regularization, smaller models and more data.

**Technical answer:** The fix should target the observed bias-variance and data diversity problem.

**Project example:** YOLOv8n and conservative augmentation suit the small dataset.

## 43. What is early stopping?
**Short answer:** Stop when validation performance stops improving.

**Technical answer:** It limits wasted compute and prevents continued fitting to training noise.

**Project example:** Patience is configured in training.yaml.

## 44. What is mixed precision?
**Short answer:** Use lower precision where safe to reduce memory and speed training.

**Technical answer:** Automatic mixed precision keeps sensitive operations in higher precision and scales gradients.

**Project example:** AMP helps the 4 GB GPU fit useful batches.

## 45. Why batch size matters?
**Short answer:** It affects memory, gradient noise and throughput.

**Technical answer:** Large batches stabilize gradients but consume memory and may need learning-rate changes.

**Project example:** Batch 4 is a safe baseline; reduce to 2 on OOM.

## 46. Why image size matters?
**Short answer:** Larger images retain detail but cost memory and latency.

**Technical answer:** Compute grows with spatial area and feature-map sizes.

**Project example:** Compare 416 and 640 for small-defect recall.

## 47. How do you select a model size?
**Short answer:** Use the smallest model meeting quality and latency targets.

**Technical answer:** Model choice is a Pareto trade-off among capacity, compute, memory and deployment cost.

**Project example:** Compare n and s; use m only with adequate hardware.

## 48. What is hyperparameter tuning?
**Short answer:** Search training choices using validation performance.

**Technical answer:** It should be bounded, reproducible and followed by a clean final test evaluation.

**Project example:** We start with ten short tuning iterations.

## 49. Why MLflow?
**Short answer:** It links configs, metrics and artifacts for reproducibility.

**Technical answer:** Experiment tracking prevents cherry-picking and enables comparison, lineage and rollback.

**Project example:** Each YOLO run logs params, results CSV and plots.

## 50. What is an ablation study?
**Short answer:** Change one component to measure its causal contribution.

**Technical answer:** Controlled comparisons avoid attributing gains to several simultaneous changes.

**Project example:** Raw versus CLAHE is one planned ablation.

## 51. How do you perform error analysis?
**Short answer:** Group and inspect systematic failure types.

**Technical answer:** Slice by class, size, confidence, blur, brightness, localization and confusion.

**Project example:** Improvements are chosen from measured failure groups.

## 52. False positive vs false negative cost?
**Short answer:** FP triggers needless review; FN misses a real defect.

**Technical answer:** Threshold choice should minimize expected business cost, not maximize one generic score.

**Project example:** Steel quality may justify recall-focused operation.

## 53. What is inference latency?
**Short answer:** Time from input to result.

**Technical answer:** Break it into decode/preprocess, model inference and postprocess, then measure percentiles.

**Project example:** The predictor and benchmark record these stages.

## 54. P50, P95 and P99?
**Short answer:** They are latency percentiles describing typical and tail behaviour.

**Technical answer:** P99 exposes rare slow requests hidden by averages.

**Project example:** Production acceptance should include a tail-latency SLO.

## 55. What is throughput?
**Short answer:** Number of images processed per unit time.

**Technical answer:** Throughput depends on batching, hardware, concurrency and latency constraints.

**Project example:** Benchmark derives images per second after warm-up.

## 56. CPU vs GPU inference?
**Short answer:** GPU usually accelerates parallel tensor operations; CPU simplifies deployment.

**Technical answer:** The answer depends on model size, batch, transfer overhead and traffic.

**Project example:** The code automatically uses CUDA when available.

## 57. Why warm up a model?
**Short answer:** First inference includes initialization overhead.

**Technical answer:** Kernel compilation, memory allocation and caches make cold latency unrepresentative.

**Project example:** Benchmark performs warm-up runs before percentiles.

## 58. Why export to ONNX?
**Short answer:** ONNX improves portability across inference runtimes.

**Technical answer:** It separates the model graph from the training framework and enables optimized engines.

**Project example:** We compare exported latency and prediction consistency.

## 59. What is model drift?
**Short answer:** Production input or output distributions change over time.

**Technical answer:** Input and prediction drift are observable without labels; performance/concept drift requires labels.

**Project example:** We monitor brightness, blur, class mix and confidence.

## 60. How would you deploy safely?
**Short answer:** Validate, containerize, canary, monitor and keep rollback ready.

**Technical answer:** A safe release includes readiness probes, versioned artifacts, shadow/canary traffic and quality gates.

**Project example:** FastAPI exposes health/readiness and Docker packages the service.

## 61. How would you explain the project end to end?
**Short answer:** Validate real data, convert labels, fine-tune YOLO, evaluate, deploy and monitor.

**Technical answer:** Emphasize decisions, leakage prevention, class/box metrics, failure analysis and hardware trade-offs.

**Project example:** Use START_HERE and DECISION_LOG as the interview narrative.
