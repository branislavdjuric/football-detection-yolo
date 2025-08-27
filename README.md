# Football Player Detection using YOLOv5 and YOLOv8

A comprehensive comparison study of YOLOv5 and YOLOv8 models for football player detection, including goalkeeper, referee, and ball detection.

## 🏆 Project Overview

This project implements and evaluates YOLOv5 and YOLOv8 models for detecting football objects in match images. The study focuses on comparing performance metrics, analyzing detection accuracy across different object classes, and providing insights for sports analytics applications.

## 📊 Key Results

| Model | mAP50 | Precision | Recall | F1-Score |
|-------|-------|-----------|--------|----------|
| **YOLOv5** | 0.266 | 0.967 | 0.231 | 0.374 |
| **YOLOv8** | 0.580 | 0.824 | 0.504 | 0.629 |
| **Improvement** | **+118%** | -15% | **+118%** | **+68%** |

### Performance Analysis by Class

- **Player Detection**: Both models excel (YOLOv5: 85.2% precision, YOLOv8: 97.7% precision)
- **Goalkeeper Detection**: YOLOv8 performs well (100% precision, 56.3% recall)
- **Referee Detection**: YOLOv8 shows good precision (100%) but lower recall (32.7%)
- **Ball Detection**: Critical issue - both models show 0% success rate

## 🚀 Features

- **Dual Model Implementation**: YOLOv5 and YOLOv8 training and evaluation
- **Comprehensive Metrics**: mAP50, Precision, Recall, F1-Score analysis
- **Visual Analysis**: Training curves, confusion matrices, and detection examples
- **Performance Comparison**: Detailed analysis of model strengths and weaknesses
- **Sports Analytics Focus**: Optimized for football match analysis

## 📁 Project Structure

```
yolo-demos/
├── dataset/                 # Custom football dataset
│   ├── train/              # Training images and labels
│   ├── valid/              # Validation images and labels
│   ├── test/               # Test images and labels
│   └── data.yaml           # Dataset configuration
├── results/                 # Training results and predictions
│   ├── yolov5/             # YOLOv5 training outputs
│   ├── yolov8/             # YOLOv8 training outputs
│   └── evaluation_report/  # Generated evaluation graphs
├── scripts/                 # Core evaluation scripts
│   ├── improved_evaluation_report.py  # Main evaluation script
│   └── precision-recall.py # Precision-recall analysis
├── yolov5/                  # YOLOv5 implementation
├── yolov5s.pt              # Pre-trained YOLOv5 weights
├── yolov8n.pt              # Pre-trained YOLOv8 weights
└── PROJECT_README.md        # This file
```

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- PyTorch
- OpenCV
- Ultralytics
- Other dependencies (see requirements below)

### Setup
```bash
# Clone the repository
git clone <repository-url>
cd yolo-demos

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 📈 Usage

### Running Evaluation
```bash
# Generate comprehensive evaluation report
python scripts/improved_evaluation_report.py
```

### Training Models

#### YOLOv5 Training
```bash
# Navigate to YOLOv5 directory
cd yolov5

# Basic training
python train.py --data ../dataset/data.yaml --weights yolov5s.pt --epochs 100

# Advanced training with custom parameters
python train.py \
    --data ../dataset/data.yaml \
    --weights yolov5s.pt \
    --epochs 100 \
    --batch-size 16 \
    --img-size 640 \
    --lr0 0.01 \
    --momentum 0.937 \
    --weight-decay 0.0005
```

#### YOLOv8 Training
```bash
# Option 1: Direct Python command
python -m ultralytics train data=../dataset/data.yaml model=yolov8n.pt epochs=100 imgsz=640 batch=16

# Option 2: Using ultralytics CLI
ultralytics train data=../dataset/data.yaml model=yolov8n.pt epochs=100 imgsz=640 batch=16

# Option 3: Advanced training with custom parameters
python -m ultralytics train \
    data=../dataset/data.yaml \
    model=yolov8n.pt \
    epochs=100 \
    imgsz=640 \
    batch=16 \
    lr0=0.01 \
    weight_decay=0.0005 \
    save_period=10 \
    patience=50 \
    optimizer=AdamW
```

### Quick Training Examples

#### Basic Training (Recommended for first run)
```bash
# YOLOv5
cd yolov5 && python train.py --data ../dataset/data.yaml --weights yolov5s.pt --epochs 50

# YOLOv8
python -m ultralytics train data=../dataset/data.yaml model=yolov8n.pt epochs=50
```

#### Production Training (Full optimization)
```bash
# YOLOv5 with full parameters
cd yolov5 && python train.py \
    --data ../dataset/data.yaml \
    --weights yolov5s.pt \
    --epochs 300 \
    --batch-size 32 \
    --img-size 640 \
    --lr0 0.01 \
    --momentum 0.937 \
    --weight-decay 0.0005 \
    --save-period 10 \
    --patience 100

# YOLOv8 with full parameters
python -m ultralytics train \
    data=../dataset/data.yaml \
    model=yolov8n.pt \
    epochs=300 \
    imgsz=640 \
    batch=32 \
    lr0=0.01 \
    weight_decay=0.0005 \
    save_period=10 \
    patience=100 \
    optimizer=AdamW \
    cos_lr=True
```

## 📊 Dataset

- **Total Images**: 312
- **Training**: 250 images (80.1%)
- **Validation**: 43 images (13.8%)
- **Testing**: 19 images (6.1%)
- **Classes**: 4 (ball, goalkeeper, player, referee)

### Dataset Classes
1. **Ball** - Football ball detection
2. **Goalkeeper** - Goalkeeper player detection
3. **Player** - Field player detection
4. **Referee** - Referee detection

## 🔍 Evaluation Metrics

- **mAP50**: Mean Average Precision at IoU threshold 0.5
- **Precision**: Accuracy of detections (TP / (TP + FP))
- **Recall**: Coverage of detections (TP / (TP + FN))
- **F1-Score**: Harmonic mean of precision and recall

## 📈 Results Analysis

### YOLOv5 Strengths
- Faster training convergence (29 epochs)
- Higher precision on main class (96.7%)
- Stable and consistent performance

### YOLOv8 Strengths
- Superior overall performance (118% mAP50 improvement)
- Detects all object classes
- Better balance between precision and recall
- Advanced anchor-free architecture

### Critical Issues Identified
1. **Ball Detection Failure**: Both models show 0% success rate
   - Possible causes: Small object size, background similarity, insufficient training data
2. **Class Imbalance**: Some classes have limited training examples
3. **Spatial Constraints**: Models struggle with small objects

## 🎯 Future Work

### Short-term Improvements (1-2 weeks)
- Data augmentation for ball detection
- Additional ball examples in dataset
- Confidence threshold optimization
- Hyperparameter tuning

### Medium-term Goals (1 month)
- Class balancing in dataset
- Transfer learning approaches
- Ensemble methods
- Multi-scale detection improvements

### Long-term Vision (3+ months)
- Real-time video detection
- Offside player counting
- Web interface for testing
- Mobile application development

## 🔧 Technical Details

### Model Configurations
- **YOLOv5**: yolov5s.pt pre-trained weights, SGD optimizer, learning rate 0.01
- **YOLOv8**: yolov8n.pt pre-trained weights, AdamW optimizer, learning rate 0.0001875

### YOLOv8 Training Details
YOLOv8 uses the ultralytics library and supports multiple training approaches:

**Key Parameters:**
- `data`: Path to dataset configuration file
- `model`: Pre-trained model weights (yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt)
- `epochs`: Number of training epochs
- `imgsz`: Input image size (default: 640)
- `batch`: Batch size (default: 16)
- `lr0`: Initial learning rate
- `weight_decay`: Weight decay for regularization
- `save_period`: Save checkpoint every N epochs

**Training Output:**
- Results saved to `runs/detect/train/` directory
- Includes training curves, confusion matrices, and model weights
- Best weights saved as `best.pt`
- Last weights saved as `last.pt`

### Key Differences: YOLOv5 vs YOLOv8 Training

| Aspect | YOLOv5 | YOLOv8 |
|--------|--------|--------|
| **Library** | Custom PyTorch implementation | Ultralytics library |
| **Command** | `python train.py` | `python -m ultralytics train` |
| **Parameters** | `--data`, `--weights`, `--epochs` | `data=`, `model=`, `epochs=` |
| **Output Dir** | `runs/train/` | `runs/detect/train/` |
| **Optimizer** | SGD (default) | AdamW (default) |
| **Architecture** | Anchor-based | Anchor-free |
| **Speed** | Faster training | Slower but more accurate |
| **Memory** | Lower memory usage | Higher memory usage |

### Hardware Requirements
- GPU recommended for training
- Minimum 8GB RAM
- Sufficient storage for dataset and models

## 📚 References

1. **YOLOv5**: Jocher, G., et al. (2020). "YOLOv5 by Ultralytics." GitHub repository.
2. **YOLOv8**: Ultralytics. (2023). "YOLOv8: State-of-the-Art YOLO Models." GitHub repository.
3. **Object Detection Survey**: Zhao, Z. Q., et al. (2019). "Object Detection with Deep Learning: A Review." IEEE TNNLS.
4. **Sports Analytics**: Memmert, D., & Rein, R. (2017). "Match Analysis, Big Data and Tactical Performance: The Future of Football." Routledge.

## 🤝 Contributing

This project is part of academic research. For questions or contributions, please contact the project maintainer.

## 📄 License

This project is for educational and research purposes. Please respect the licenses of the underlying YOLO implementations and datasets.

## 🏆 Project Status

- ✅ **Completed**: Model training and evaluation
- ✅ **Completed**: Performance analysis and comparison
- ✅ **Completed**: Visual result generation
- 🚧 **In Progress**: Documentation and optimization
- 🔮 **Planned**: Real-time application development

---

**Author**: Branislav Đurić  
**Course**: 13M051KV – Computer Vision  
**Institution**: Department of Signals and Systems, Faculty of Electrical Engineering, University of Belgrade  
**Year**: 2023/3036
