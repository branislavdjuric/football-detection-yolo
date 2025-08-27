# Setup Guide - Football Player Detection Project

## Quick Start

### 1. Clone Repository
```bash
git clone <your-repository-url>
cd yolo-demos
```

### 2. Setup Virtual Environment
```bash
# Create virtual environment
python -m venv venv

# Activate (Linux/Mac)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run Evaluation
```bash
# Generate comprehensive evaluation report
python scripts/improved_evaluation_report.py
```

## Project Structure

```
yolo-demos/
├── PROJECT_README.md              # Main project documentation
├── SETUP.md                       # This setup guide
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore rules
├── .gitattributes                 # Git LFS configuration
├── scripts/                       # Core evaluation scripts
│   └── improved_evaluation_report.py
├── dataset/                       # Football dataset (not in git)
├── results/                       # Training results (not in git)
├── evaluation_report/             # Generated graphs (not in git)
├── yolov5/                        # YOLOv5 implementation
├── yolov5s.pt                     # Pre-trained weights (not in git)
└── yolov8n.pt                     # Pre-trained weights (not in git)
```

## Important Notes

- **Large files** (models, dataset, results) are excluded from git
- **Evaluation results** are generated when running scripts
- **Virtual environment** is required for dependencies
- **GPU recommended** for training (not required for evaluation)

## Troubleshooting

### Common Issues

1. **Import errors**: Make sure virtual environment is activated
2. **Missing dependencies**: Run `pip install -r requirements.txt`
3. **Large file errors**: Check .gitignore and .gitattributes
4. **Permission errors**: Use `sudo` for system-wide installations

### Getting Help

- Check `PROJECT_README.md` for detailed documentation
- Review error messages for specific issues
- Ensure all dependencies are properly installed
