#!/usr/bin/env python3
"""
Improved Football Detection Evaluation Report Generator
YOLOv5 vs YOLOv8 Football Detection Analysis

This script generates a comprehensive evaluation report comparing YOLOv5 and YOLOv8
models trained on a custom football dataset with 4 classes:
- ball
- goalkeeper  
- player
- referee
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
import cv2
from sklearn.metrics import confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class FootballDetectionEvaluator:
    def __init__(self, dataset_path="dataset", results_path="results"):
        self.dataset_path = Path(dataset_path)
        self.results_path = Path(results_path)
        self.class_names = ['ball', 'goalkeeper', 'player', 'referee']
        self.class_colors = ['red', 'blue', 'green', 'orange']
        
        # Paths to model results
        self.y5_results = self.results_path / "yolov5" / "yolov5_football9"
        self.y8_results = self.results_path / "yolov8" / "yolov8_football"
        
        # Paths to predictions - check for full evaluation results first
        y5_preds_base = self.results_path / "yolov5_preds"
        y8_preds_base = self.results_path / "yolov8_preds"
        
        # Check for full evaluation results first
        if (y5_preds_base / "full_eval" / "labels").exists():
            self.y5_preds = y5_preds_base / "full_eval" / "labels"
        elif (y5_preds_base / "run1" / "labels").exists():
            self.y5_preds = y5_preds_base / "run1" / "labels"
        elif (y5_preds_base / "run2" / "labels").exists():
            self.y5_preds = y5_preds_base / "run2" / "labels"
        else:
            self.y5_preds = y5_preds_base
            
        if (y8_preds_base / "full_eval" / "labels").exists():
            self.y8_preds = y8_preds_base / "full_eval" / "labels"
        elif (y8_preds_base / "run1" / "labels").exists():
            self.y8_preds = y8_preds_base / "run1" / "labels"
        elif (y8_preds_base / "run2" / "labels").exists():
            self.y8_preds = y8_preds_base / "run2" / "labels"
        else:
            self.y8_preds = y8_preds_base
        
        # Create output directory
        self.report_dir = Path("evaluation_report")
        self.report_dir.mkdir(exist_ok=True)
        
    def load_training_results(self):
        """Load training results from CSV files"""
        print("📊 Loading training results...")
        
        results = {}
        
        # Load YOLOv5 results
        y5_csv = self.y5_results / "results.csv"
        if y5_csv.exists():
            y5_df = pd.read_csv(y5_csv)
            y5_df.columns = [c.strip() for c in y5_df.columns]
            results['YOLOv5'] = y5_df
        else:
            print(f"⚠️  YOLOv5 results not found at {y5_csv}")
            results['YOLOv5'] = None
            
        # Load YOLOv8 results
        y8_csv = self.y8_results / "results.csv"
        if y8_csv.exists():
            y8_df = pd.read_csv(y8_csv)
            results['YOLOv8'] = y8_df
        else:
            print(f"⚠️  YOLOv8 results not found at {y8_csv}")
            results['YOLOv8'] = None
            
        return results
    
    def extract_final_metrics(self, results):
        """Extract final training metrics"""
        print("📈 Extracting final metrics...")
        
        metrics = {}
        
        for model_name, df in results.items():
            if df is None:
                metrics[model_name] = {}
                continue
                
            # Extract final epoch metrics
            final_row = df.iloc[-1]
            
            # Map metric names (handle different YOLO versions)
            metric_mapping = {
                'mAP50': ['metrics/mAP_0.5', 'metrics/mAP50(B)', 'mAP50'],
                'mAP50-95': ['metrics/mAP_0.5:0.95', 'metrics/mAP50-95(B)', 'mAP50-95'],
                'Precision': ['metrics/precision', 'metrics/precision(B)', 'precision'],
                'Recall': ['metrics/recall', 'metrics/recall(B)', 'recall']
            }
            
            model_metrics = {}
            for metric_name, possible_cols in metric_mapping.items():
                value = None
                for col in possible_cols:
                    if col in df.columns:
                        value = final_row[col]
                        break
                model_metrics[metric_name] = value
                
            metrics[model_name] = model_metrics
            
        return metrics
    
    def plot_training_curves(self, results):
        """Plot training curves for both models"""
        print("📊 Plotting training curves...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Training Curves: YOLOv5 vs YOLOv8', fontsize=16, fontweight='bold')
        
        metrics_to_plot = ['metrics/mAP_0.5', 'metrics/precision', 'metrics/recall', 'train/box_loss']
        
        for i, metric in enumerate(metrics_to_plot):
            ax = axes[i//2, i%2]
            
            for model_name, df in results.items():
                if df is None or metric not in df.columns:
                    continue
                    
                epochs = range(1, len(df) + 1)
                values = df[metric].values
                
                # Clean data (remove NaN/inf values)
                valid_mask = np.isfinite(values)
                if np.any(valid_mask):
                    ax.plot(np.array(epochs)[valid_mask], values[valid_mask], 
                           label=model_name, linewidth=2, marker='o', markersize=3)
            
            ax.set_xlabel('Epoch')
            ax.set_ylabel(metric.split('/')[-1].replace('_', ' ').title())
            ax.set_title(f'{metric.split("/")[-1].replace("_", " ").title()}')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
        plt.tight_layout()
        plt.savefig(self.report_dir / "training_curves.png", dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_metrics_comparison(self, metrics):
        """Plot final metrics comparison"""
        print("📊 Plotting metrics comparison...")
        
        # Prepare data for plotting
        plot_data = []
        for model_name, model_metrics in metrics.items():
            for metric_name, value in model_metrics.items():
                if value is not None:
                    plot_data.append({
                        'Model': model_name,
                        'Metric': metric_name,
                        'Value': value
                    })
        
        if not plot_data:
            print("⚠️  No metrics data available for plotting")
            return
            
        df_plot = pd.DataFrame(plot_data)
        
        # Create comparison plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Final Model Performance Comparison', fontsize=16, fontweight='bold')
        
        # mAP comparison
        ax1 = axes[0, 0]
        map_data = df_plot[df_plot['Metric'].str.contains('mAP')]
        if not map_data.empty:
            sns.barplot(data=map_data, x='Metric', y='Value', hue='Model', ax=ax1)
            ax1.set_title('mAP Comparison')
            ax1.set_ylabel('Score')
            ax1.tick_params(axis='x', rotation=45)
        
        # Precision/Recall comparison
        ax2 = axes[0, 1]
        pr_data = df_plot[df_plot['Metric'].isin(['Precision', 'Recall'])]
        if not pr_data.empty:
            sns.barplot(data=pr_data, x='Metric', y='Value', hue='Model', ax=ax2)
            ax2.set_title('Precision & Recall Comparison')
            ax2.set_ylabel('Score')
            ax2.set_ylim(0, 1)
        
        # Overall performance radar chart
        ax3 = axes[1, 0]
        # Create radar chart data
        radar_data = df_plot.pivot(index='Metric', columns='Model', values='Value')
        if not radar_data.empty:
            radar_data.plot(kind='bar', ax=ax3)
            ax3.set_title('Overall Performance Comparison')
            ax3.set_ylabel('Score')
            ax3.tick_params(axis='x', rotation=45)
            ax3.legend()
        
        # Performance summary table
        ax4 = axes[1, 1]
        ax4.axis('tight')
        ax4.axis('off')
        
        # Create summary table
        summary_data = []
        for model_name, model_metrics in metrics.items():
            row = [model_name]
            for metric_name in ['mAP50', 'Precision', 'Recall']:
                value = model_metrics.get(metric_name, 'N/A')
                if isinstance(value, (int, float)):
                    row.append(f"{value:.3f}")
                else:
                    row.append(str(value))
            summary_data.append(row)
        
        table = ax4.table(cellText=summary_data,
                         colLabels=['Model', 'mAP50', 'Precision', 'Recall'],
                         cellLoc='center',
                         loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        ax4.set_title('Performance Summary')
        
        plt.tight_layout()
        plt.savefig(self.report_dir / "metrics_comparison.png", dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_predictions(self):
        """Analyze prediction files and create confusion matrices"""
        print("🔍 Analyzing predictions...")
        
        # Load ground truth and predictions
        gt_dir = self.dataset_path / "valid" / "labels"
        images_dir = self.dataset_path / "valid" / "images"
        
        if not gt_dir.exists() or not images_dir.exists():
            print(f"⚠️  Validation data not found at {gt_dir} or {images_dir}")
            return
            
        # Load predictions
        y5_preds = self.load_predictions(self.y5_preds, images_dir)
        y8_preds = self.load_predictions(self.y8_preds, images_dir)
        gt_labels = self.load_ground_truth(gt_dir, images_dir)
        
        print(f"📊 Loaded {len(y5_preds)} YOLOv5 predictions")
        print(f"📊 Loaded {len(y8_preds)} YOLOv8 predictions")
        print(f"📊 Loaded {len(gt_labels)} ground truth labels")
        
        # Check if we have enough predictions for meaningful analysis
        if len(y5_preds) < 5 or len(y8_preds) < 5:
            print("⚠️  Limited prediction data available. Only analyzing available samples.")
            print("💡 To get full evaluation, run models on validation set:")
            print("   - YOLOv5: python yolov5/detect.py --weights results/yolov5/yolov5_football9/weights/best.pt --source dataset/valid/images --save-txt --project results/yolov5_preds")
            print("   - YOLOv8: python yolov8/detect.py --weights results/yolov8/yolov8_football/weights/best.pt --source dataset/valid/images --save-txt --project results/yolov8_preds")
            
            # Analyze only the available samples
            self.analyze_available_samples(y5_preds, y8_preds, gt_labels)
        else:
            # Create confusion matrices
            self.create_confusion_matrices(y5_preds, y8_preds, gt_labels)
            
        # Analyze class-wise performance
        self.analyze_class_performance(y5_preds, y8_preds, gt_labels)
    
    def analyze_available_samples(self, y5_preds, y8_preds, gt_labels):
        """Analyze the limited samples we have available"""
        print("📊 Analyzing available samples...")
        
        # Find images that have both predictions and ground truth
        common_images = set(y5_preds.keys()) & set(y8_preds.keys()) & set(gt_labels.keys())
        
        if not common_images:
            print("⚠️  No common images found between predictions and ground truth")
            return
            
        print(f"📊 Found {len(common_images)} common images for analysis")
        
        # Create a simple comparison table
        comparison_data = []
        for img_name in sorted(common_images):
            gt_count = len(gt_labels[img_name])
            y5_count = len(y5_preds[img_name])
            y8_count = len(y8_preds[img_name])
            
            comparison_data.append({
                'Image': img_name,
                'Ground Truth': gt_count,
                'YOLOv5': y5_count,
                'YOLOv8': y8_count,
                'Y5_Diff': y5_count - gt_count,
                'Y8_Diff': y8_count - gt_count
            })
        
        # Create comparison plot
        if comparison_data:
            self.plot_sample_comparison(comparison_data)
            
            # Save comparison data
            with open(self.report_dir / "sample_comparison.json", 'w') as f:
                json.dump(comparison_data, f, indent=2)
    
    def plot_sample_comparison(self, comparison_data):
        """Plot comparison of available samples"""
        print("📊 Plotting sample comparison...")
        
        df = pd.DataFrame(comparison_data)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Sample Analysis: Available Predictions vs Ground Truth', fontsize=16, fontweight='bold')
        
        # Detection count comparison
        ax1 = axes[0, 0]
        x = np.arange(len(df))
        width = 0.25
        
        ax1.bar(x - width, df['Ground Truth'], width, label='Ground Truth', color='green', alpha=0.7)
        ax1.bar(x, df['YOLOv5'], width, label='YOLOv5', color='red', alpha=0.7)
        ax1.bar(x + width, df['YOLOv8'], width, label='YOLOv8', color='blue', alpha=0.7)
        
        ax1.set_xlabel('Image Index')
        ax1.set_ylabel('Detection Count')
        ax1.set_title('Detection Count Comparison')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Difference from ground truth
        ax2 = axes[0, 1]
        ax2.bar(x - width/2, df['Y5_Diff'], width, label='YOLOv5', color='red', alpha=0.7)
        ax2.bar(x + width/2, df['Y8_Diff'], width, label='YOLOv8', color='blue', alpha=0.7)
        ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
        
        ax2.set_xlabel('Image Index')
        ax2.set_ylabel('Difference from Ground Truth')
        ax2.set_title('Detection Difference (Positive = Over-detection, Negative = Under-detection)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Model comparison scatter
        ax3 = axes[1, 0]
        ax3.scatter(df['YOLOv5'], df['YOLOv8'], alpha=0.7, s=100)
        ax3.plot([0, df[['YOLOv5', 'YOLOv8']].max().max()], [0, df[['YOLOv5', 'YOLOv8']].max().max()], 'k--', alpha=0.5)
        ax3.set_xlabel('YOLOv5 Detections')
        ax3.set_ylabel('YOLOv8 Detections')
        ax3.set_title('YOLOv5 vs YOLOv8 Detection Correlation')
        ax3.grid(True, alpha=0.3)
        
        # Summary statistics
        ax4 = axes[1, 1]
        ax4.axis('tight')
        ax4.axis('off')
        
        # Calculate summary stats
        y5_mae = abs(df['Y5_Diff']).mean()
        y8_mae = abs(df['Y8_Diff']).mean()
        y5_corr = df['YOLOv5'].corr(df['Ground Truth'])
        y8_corr = df['YOLOv8'].corr(df['Ground Truth'])
        
        summary_data = [
            ['Metric', 'YOLOv5', 'YOLOv8'],
            ['Mean Absolute Error', f'{y5_mae:.2f}', f'{y8_mae:.2f}'],
            ['Correlation with GT', f'{y5_corr:.3f}', f'{y8_corr:.3f}'],
            ['Total Detections', df['YOLOv5'].sum(), df['YOLOv8'].sum()],
            ['GT Total', df['Ground Truth'].sum(), df['Ground Truth'].sum()]
        ]
        
        table = ax4.table(cellText=summary_data,
                         cellLoc='center',
                         loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        ax4.set_title('Summary Statistics')
        
        plt.tight_layout()
        plt.savefig(self.report_dir / "sample_comparison.png", dpi=300, bbox_inches='tight')
        plt.show()
    
    def load_predictions(self, preds_dir, images_dir):
        """Load prediction files"""
        predictions = {}
        
        if not preds_dir.exists():
            return predictions
            
        for img_file in os.listdir(images_dir):
            if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
                
            base_name = os.path.splitext(img_file)[0]
            pred_file = preds_dir / f"{base_name}.txt"
            
            if pred_file.exists():
                with open(pred_file, 'r') as f:
                    lines = f.readlines()
                    preds = []
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            confidence = float(parts[5]) if len(parts) > 5 else 1.0
                            preds.append((class_id, confidence))
                    predictions[base_name] = preds
            else:
                predictions[base_name] = []
                
        return predictions
    
    def load_ground_truth(self, gt_dir, images_dir):
        """Load ground truth labels"""
        gt_labels = {}
        
        for img_file in os.listdir(images_dir):
            if not img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
                
            base_name = os.path.splitext(img_file)[0]
            gt_file = gt_dir / f"{base_name}.txt"
            
            if gt_file.exists():
                with open(gt_file, 'r') as f:
                    lines = f.readlines()
                    labels = []
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            labels.append(class_id)
                    gt_labels[base_name] = labels
            else:
                gt_labels[base_name] = []
                
        return gt_labels
    
    def create_confusion_matrices(self, y5_preds, y8_preds, gt_labels):
        """Create confusion matrices for both models"""
        print("📊 Creating confusion matrices...")
        
        # Flatten all predictions and ground truth
        def flatten_predictions(preds_dict):
            all_preds = []
            for preds in preds_dict.values():
                all_preds.extend([pred[0] for pred in preds])
            return all_preds
        
        def flatten_ground_truth(gt_dict):
            all_gt = []
            for labels in gt_dict.values():
                all_gt.extend(labels)
            return all_gt
        
        y5_flat = flatten_predictions(y5_preds)
        y8_flat = flatten_predictions(y8_preds)
        gt_flat = flatten_ground_truth(gt_labels)
        
        # Check if we have predictions
        if len(y5_flat) == 0 or len(y8_flat) == 0:
            print("⚠️  No predictions found. Skipping confusion matrix generation.")
            return
        
        # Ensure we have the same number of samples
        min_samples = min(len(gt_flat), len(y5_flat), len(y8_flat))
        if min_samples == 0:
            print("⚠️  No valid samples found. Skipping confusion matrix generation.")
            return
            
        # Truncate to minimum length
        gt_flat = gt_flat[:min_samples]
        y5_flat = y5_flat[:min_samples]
        y8_flat = y8_flat[:min_samples]
        
        print(f"📊 Creating confusion matrices with {min_samples} samples")
        
        # Create confusion matrices
        cm_y5 = confusion_matrix(gt_flat, y5_flat, labels=range(len(self.class_names)))
        cm_y8 = confusion_matrix(gt_flat, y8_flat, labels=range(len(self.class_names)))
        
        # Plot confusion matrices
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('Confusion Matrices: YOLOv5 vs YOLOv8', fontsize=16, fontweight='bold')
        
        # YOLOv5 confusion matrix
        im1 = axes[0].imshow(cm_y5, cmap='Blues', aspect='auto')
        axes[0].set_title('YOLOv5 Confusion Matrix', fontweight='bold')
        axes[0].set_xlabel('Predicted Class')
        axes[0].set_ylabel('True Class')
        axes[0].set_xticks(range(len(self.class_names)))
        axes[0].set_yticks(range(len(self.class_names)))
        axes[0].set_xticklabels(self.class_names, rotation=45)
        axes[0].set_yticklabels(self.class_names)
        
        # Add text annotations
        for i in range(len(self.class_names)):
            for j in range(len(self.class_names)):
                text = axes[0].text(j, i, cm_y5[i, j],
                                   ha="center", va="center", color="black", fontweight='bold')
        
        # YOLOv8 confusion matrix
        im2 = axes[1].imshow(cm_y8, cmap='Greens', aspect='auto')
        axes[1].set_title('YOLOv8 Confusion Matrix', fontweight='bold')
        axes[1].set_xlabel('Predicted Class')
        axes[1].set_ylabel('True Class')
        axes[1].set_xticks(range(len(self.class_names)))
        axes[1].set_xticklabels(self.class_names, rotation=45)
        axes[1].set_yticklabels(self.class_names)
        
        # Add text annotations
        for i in range(len(self.class_names)):
            for j in range(len(self.class_names)):
                text = axes[1].text(j, i, cm_y8[i, j],
                                   ha="center", va="center", color="black", fontweight='bold')
        
        # Add colorbars
        fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
        fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
        
        plt.tight_layout()
        plt.savefig(self.report_dir / "confusion_matrices.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        # Save confusion matrix data
        cm_data = {
            'YOLOv5': cm_y5.tolist(),
            'YOLOv8': cm_y8.tolist(),
            'class_names': self.class_names
        }
        
        with open(self.report_dir / "confusion_matrices.json", 'w') as f:
            json.dump(cm_data, f, indent=2)
    
    def analyze_class_performance(self, y5_preds, y8_preds, gt_labels):
        """Analyze performance for each class"""
        print("📊 Analyzing class-wise performance...")
        
        # Calculate metrics for each class
        class_metrics = {}
        
        for class_id, class_name in enumerate(self.class_names):
            class_metrics[class_name] = {}
            
            # Calculate metrics for YOLOv5
            tp_y5, fp_y5, fn_y5 = self.calculate_class_metrics(y5_preds, gt_labels, class_id)
            precision_y5 = tp_y5 / (tp_y5 + fp_y5) if (tp_y5 + fp_y5) > 0 else 0
            recall_y5 = tp_y5 / (tp_y5 + fn_y5) if (tp_y5 + fn_y5) > 0 else 0
            f1_y5 = 2 * (precision_y5 * recall_y5) / (precision_y5 + recall_y5) if (precision_y5 + recall_y5) > 0 else 0
            
            # Calculate metrics for YOLOv8
            tp_y8, fp_y8, fn_y8 = self.calculate_class_metrics(y8_preds, gt_labels, class_id)
            precision_y8 = tp_y8 / (tp_y8 + fp_y8) if (tp_y8 + fp_y8) > 0 else 0
            recall_y8 = tp_y8 / (tp_y8 + fn_y8) if (tp_y8 + fn_y8) > 0 else 0
            f1_y8 = 2 * (precision_y8 * recall_y8) / (precision_y8 + recall_y8) if (precision_y8 + recall_y8) > 0 else 0
            
            class_metrics[class_name] = {
                'YOLOv5': {'Precision': precision_y5, 'Recall': recall_y5, 'F1': f1_y5, 'TP': tp_y5, 'FP': fp_y5, 'FN': fn_y5},
                'YOLOv8': {'Precision': precision_y8, 'Recall': recall_y8, 'F1': f1_y8, 'TP': tp_y8, 'FP': fp_y8, 'FN': fn_y8}
            }
        
        # Plot class-wise performance
        self.plot_class_performance(class_metrics)
        
        # Save class metrics
        with open(self.report_dir / "class_metrics.json", 'w') as f:
            json.dump(class_metrics, f, indent=2)
    
    def calculate_class_metrics(self, predictions, gt_labels, class_id):
        """Calculate TP, FP, FN for a specific class"""
        tp, fp, fn = 0, 0, 0
        
        for img_name in gt_labels.keys():
            gt_count = gt_labels[img_name].count(class_id)
            pred_count = sum(1 for pred in predictions.get(img_name, []) if pred[0] == class_id)
            
            # True positives (correctly predicted)
            tp += min(gt_count, pred_count)
            
            # False positives (over-predicted)
            if pred_count > gt_count:
                fp += pred_count - gt_count
                
            # False negatives (under-predicted)
            if gt_count > pred_count:
                fn += gt_count - pred_count
        
        return tp, fp, fn
    
    def plot_class_performance(self, class_metrics):
        """Plot class-wise performance comparison"""
        print("📊 Plotting class-wise performance...")
        
        # Prepare data for plotting
        metrics = ['Precision', 'Recall', 'F1']
        models = ['YOLOv5', 'YOLOv8']
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('Class-wise Performance Comparison', fontsize=16, fontweight='bold')
        
        for i, metric in enumerate(metrics):
            ax = axes[i]
            
            # Extract data for this metric
            x = np.arange(len(self.class_names))
            width = 0.35
            
            y5_values = [class_metrics[class_name]['YOLOv5'][metric] for class_name in self.class_names]
            y8_values = [class_metrics[class_name]['YOLOv8'][metric] for class_name in self.class_names]
            
            # Create bars
            bars1 = ax.bar(x - width/2, y5_values, width, label='YOLOv5', alpha=0.8, color='skyblue')
            bars2 = ax.bar(x + width/2, y8_values, width, label='YOLOv8', alpha=0.8, color='lightcoral')
            
            # Customize plot
            ax.set_xlabel('Class')
            ax.set_ylabel(metric)
            ax.set_title(f'{metric} by Class')
            ax.set_xticks(x)
            ax.set_xticklabels(self.class_names, rotation=45)
            ax.set_ylim(0, 1)
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bar in bars1:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=8)
            
            for bar in bars2:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(self.report_dir / "class_performance.png", dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_visual_examples(self):
        """Create visual examples showing detections, false positives, and false negatives"""
        print("🖼️  Creating visual examples...")
        
        # Load sample images and their predictions
        sample_images = list((self.dataset_path / "valid" / "images").glob("*.jpg"))[:10]  # Take first 10 images
        
        if not sample_images:
            print("⚠️  No sample images found")
            return
        
        # Create visual comparison
        fig, axes = plt.subplots(5, 3, figsize=(18, 25))
        fig.suptitle('Visual Comparison: Ground Truth vs YOLOv5 vs YOLOv8', fontsize=16, fontweight='bold')
        
        for i, img_path in enumerate(sample_images[:5]):  # Show first 5 images
            img_name = img_path.stem
            
            # Load image
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Load ground truth
            gt_file = self.dataset_path / "valid" / "labels" / f"{img_name}.txt"
            gt_boxes = []
            if gt_file.exists():
                with open(gt_file, 'r') as f:
                    for line in f.readlines():
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            x_center = float(parts[1])
                            y_center = float(parts[2])
                            width = float(parts[3])
                            height = float(parts[4])
                            gt_boxes.append((class_id, x_center, y_center, width, height))
            
            # Load YOLOv5 predictions
            y5_file = self.y5_preds / f"{img_name}.txt"
            y5_boxes = []
            if y5_file.exists():
                with open(y5_file, 'r') as f:
                    for line in f.readlines():
                        parts = line.strip().split()
                        if len(parts) >= 6:
                            class_id = int(parts[0])
                            x_center = float(parts[1])
                            y_center = float(parts[2])
                            width = float(parts[3])
                            height = float(parts[4])
                            confidence = float(parts[5])
                            y5_boxes.append((class_id, x_center, y_center, width, height, confidence))
            
            # Load YOLOv8 predictions
            y8_file = self.y8_preds / f"{img_name}.txt"
            y8_boxes = []
            if y8_file.exists():
                with open(y8_file, 'r') as f:
                    for line in f.readlines():
                        parts = line.strip().split()
                        if len(parts) >= 6:
                            class_id = int(parts[0])
                            x_center = float(parts[1])
                            y_center = float(parts[2])
                            width = float(parts[3])
                            height = float(parts[4])
                            confidence = float(parts[5])
                            y8_boxes.append((class_id, x_center, y_center, width, height, confidence))
            
            # Draw ground truth
            ax1 = axes[i, 0]
            ax1.imshow(img)
            ax1.set_title(f'Ground Truth - {img_name}', fontsize=10)
            self.draw_boxes(ax1, gt_boxes, img.shape, 'green', 'GT')
            ax1.axis('off')
            
            # Draw YOLOv5 predictions
            ax2 = axes[i, 1]
            ax2.imshow(img)
            ax2.set_title(f'YOLOv5 Predictions - {img_name}', fontsize=10)
            self.draw_boxes(ax2, y5_boxes, img.shape, 'red', 'Y5')
            ax2.axis('off')
            
            # Draw YOLOv8 predictions
            ax3 = axes[i, 2]
            ax3.imshow(img)
            ax3.set_title(f'YOLOv8 Predictions - {img_name}', fontsize=10)
            self.draw_boxes(ax3, y8_boxes, img.shape, 'blue', 'Y8')
            ax3.axis('off')
        
        plt.tight_layout()
        plt.savefig(self.report_dir / "visual_comparison.png", dpi=300, bbox_inches='tight')
        plt.show()
    
    def draw_boxes(self, ax, boxes, img_shape, color, prefix):
        """Draw bounding boxes on image"""
        img_height, img_width = img_shape[:2]
        
        for box in boxes:
            if len(box) >= 5:
                class_id = box[0]
                x_center = box[1] * img_width
                y_center = box[2] * img_height
                width = box[3] * img_width
                height = box[4] * img_height
                
                # Convert to corner coordinates
                x1 = x_center - width / 2
                y1 = y_center - height / 2
                x2 = x_center + width / 2
                y2 = y_center + height / 2
                
                # Draw rectangle
                rect = plt.Rectangle((x1, y1), width, height, 
                                   linewidth=2, edgecolor=color, facecolor='none')
                ax.add_patch(rect)
                
                # Add label
                class_name = self.class_names[class_id] if class_id < len(self.class_names) else f'Class_{class_id}'
                if len(box) > 5:  # Has confidence
                    confidence = box[5]
                    label = f'{prefix}: {class_name} ({confidence:.2f})'
                else:
                    label = f'{prefix}: {class_name}'
                
                ax.text(x1, y1-5, label, color=color, fontsize=8, 
                       bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
    
    def generate_report(self):
        """Generate comprehensive evaluation report"""
        print("📝 Generating comprehensive evaluation report...")
        
        # Load training results
        results = self.load_training_results()
        
        # Extract final metrics
        metrics = self.extract_final_metrics(results)
        
        # Generate plots
        self.plot_training_curves(results)
        self.plot_metrics_comparison(metrics)
        
        # Analyze predictions
        self.analyze_predictions()
        
        # Create visual examples
        self.create_visual_examples()
        
        # Generate text report
        self.generate_text_report(metrics, results)
        
        print(f"✅ Comprehensive evaluation report generated in {self.report_dir}/")
    
    def generate_text_report(self, metrics, results):
        """Generate text-based evaluation report"""
        print("📝 Generating text report...")
        
        report_content = f"""
# Football Detection Model Evaluation Report
## YOLOv5 vs YOLOv8 Performance Analysis

**Generated on:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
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

"""
        
        # Add metrics comparison
        for metric_name in ['mAP50', 'Precision', 'Recall']:
            y5_val = metrics.get('YOLOv5', {}).get(metric_name, 'N/A')
            y8_val = metrics.get('YOLOv8', {}).get(metric_name, 'N/A')
            
            if isinstance(y5_val, (int, float)) and isinstance(y8_val, (int, float)):
                better_model = 'YOLOv5' if y5_val > y8_val else 'YOLOv8'
                diff = abs(y5_val - y8_val)
                report_content += f"- **{metric_name}:** YOLOv5={y5_val:.3f}, YOLOv8={y8_val:.3f} (Better: {better_model}, Difference: {diff:.3f})\n"
            else:
                report_content += f"- **{metric_name}:** YOLOv5={y5_val}, YOLOv8={y8_val}\n"
        
        report_content += """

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
python detect.py --weights ../results/yolov5/yolov5_football9/weights/best.pt \\
                 --source ../dataset/valid/images \\
                 --save-txt \\
                 --project ../results/yolov5_preds \\
                 --name full_eval
```

### 2. Run YOLOv8 on Validation Set
```bash
cd yolov8
python detect.py --weights ../results/yolov8/yolov8_football/weights/best.pt \\
                 --source ../dataset/valid/images \\
                 --save-txt \\
                 --project ../results/yolov8_preds \\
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
"""
        
        # Save report
        with open(self.report_dir / "evaluation_report.md", 'w') as f:
            f.write(report_content)
        
        print(f"📄 Text report saved to {self.report_dir}/evaluation_report.md")

def main():
    """Main function to run the evaluation"""
    print("🚀 Starting Improved Football Detection Evaluation...")
    print("=" * 60)
    
    # Initialize evaluator
    evaluator = FootballDetectionEvaluator()
    
    # Generate comprehensive report
    evaluator.generate_report()
    
    print("=" * 60)
    print("🎉 Evaluation complete! Check the 'evaluation_report' folder for results.")
    print("\nGenerated files:")
    for file_path in evaluator.report_dir.glob("*"):
        print(f"  - {file_path.name}")

if __name__ == "__main__":
    main()
