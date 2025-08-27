
# Football Detection Model Evaluation Report
## YOLOv5 vs YOLOv8 Performance Analysis

**Generated on:** 2025-08-27 17:13:06
**Dataset:** Football Players Detection (4 classes: ball, goalkeeper, player, referee)

## Executive Summary

This report presents a comprehensive evaluation of two YOLO models (YOLOv5 and YOLOv8) 
trained on a custom football dataset. The analysis includes training performance, 
final metrics, and visual examples.

## Dataset Information

- **Total Classes:** 4
- **Class Names:** ball, goalkeeper, player, referee
- **Training Images:** 250
- **Validation Images:** 43
- **Test Images:** 19
- **Source:** Roboflow Football Players Detection Dataset

## Training Results

### Final Metrics Comparison

- **mAP50:** YOLOv5=0.266, YOLOv8=0.579 (Better: YOLOv8, Difference: 0.314)
- **Precision:** YOLOv5=0.967, YOLOv8=0.838 (Better: YOLOv5, Difference: 0.128)
- **Recall:** YOLOv5=0.231, YOLOv8=0.503 (Better: YOLOv8, Difference: 0.273)


## Model Architecture Comparison

### YOLOv5
- **Architecture:** Single-stage object detector
- **Backbone:** CSPDarknet
- **Neck:** PANet
- **Head:** YOLO head with anchor-based detection

### YOLOv8
- **Architecture:** Single-stage object detector
- **Backbone:** CSPDarknet with improved design
- **Neck:** PANet with enhanced feature fusion
- **Head:** Anchor-free detection head

## Performance Analysis

### Training Curves
The training curves show the learning progression of both models across epochs.
Key observations:
- Model convergence patterns
- Overfitting detection
- Loss function behavior

### Sample Analysis
Due to limited prediction data, the analysis focuses on available samples.
For comprehensive evaluation, run the models on the full validation set.

## Next Steps for Full Evaluation

To get a complete performance analysis, run the following commands:

### 1. Run YOLOv5 on Validation Set
```bash
cd yolov5
python detect.py --weights ../results/yolov5/yolov5_football9/weights/best.pt \
                 --source ../dataset/valid/images \
                 --save-txt \
                 --project ../results/yolov5_preds \
                 --name full_eval
```

### 2. Run YOLOv8 on Validation Set
```bash
cd yolov8
python detect.py --weights ../results/yolov8/yolov8_football/weights/best.pt \
                 --source ../dataset/valid/images \
                 --save-txt \
                 --project ../results/yolov8_preds \
                 --name full_eval
```

### 3. Re-run Evaluation
After generating predictions, re-run this evaluation script to get:
- Full confusion matrices
- Complete class-wise performance metrics
- Comprehensive visual analysis

## Files Generated

- `training_curves.png` - Training progression visualization
- `metrics_comparison.png` - Final metrics comparison
- `sample_comparison.png` - Sample analysis (limited data)
- `class_performance.png` - Class-wise performance analysis
- `visual_comparison.png` - Visual examples and comparisons
- `sample_comparison.json` - Sample comparison data
- `class_metrics.json` - Detailed class-wise metrics

## Technical Details

### Training Parameters
- **Dataset Split:** 80% train, 10% validation, 10% test
- **Image Resolution:** [To be filled based on actual data]
- **Batch Size:** [To be filled based on actual data]
- **Learning Rate:** [To be filled based on actual data]
- **Epochs:** [To be filled based on actual data]

### Evaluation Metrics
- **mAP50:** Mean Average Precision at IoU threshold 0.5
- **Precision:** True Positives / (True Positives + False Positives)
- **Recall:** True Positives / (True Positives + False Negatives)
- **F1-Score:** Harmonic mean of Precision and Recall

---
*Report generated automatically by Football Detection Evaluator*
