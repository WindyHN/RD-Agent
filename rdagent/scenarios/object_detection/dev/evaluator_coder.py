"""
Object Detection Evaluator Coder
Handles the evaluation pipeline for object detection models using COCO metrics
"""
import os
from rdagent.core.developer import Developer
from rdagent.scenarios.object_detection.experiment.experiment import ObjectDetectionExperiment, ObjectDetectionTask
from rdagent.scenarios.object_detection import ObjectDetectionScenario
from rdagent.log import rdagent_logger as logger


class ObjectDetectionEvaluatorCoder(Developer):
    """Developer for object detection evaluation pipeline"""
    
    def __init__(self, scen: ObjectDetectionScenario):
        super().__init__(scen)
        self.scen: ObjectDetectionScenario = scen

    def develop(self, exp: ObjectDetectionExperiment) -> ObjectDetectionExperiment:
        """
        Develop the evaluation pipeline for object detection
        This includes metrics computation, performance assessment, and result reporting
        """
        logger.info("Starting object detection evaluator development...")
        
        # Iterate through sub-tasks to implement the evaluator
        for i, task in enumerate(exp.sub_tasks):
            if task.task_type == "evaluation":
                logger.info(f"Implementing evaluation task: {task.name}")
                
                # Generate evaluation code for object detection
                evaluator_code = self._generate_evaluator_code(task)
                
                # Add the evaluator code to the workspace
                if exp.sub_workspace_list[i] is None:
                    exp.sub_workspace_list[i] = exp.experiment_workspace.copy()
                
                exp.sub_workspace_list[i].inject_files(evaluator_py=evaluator_code)
        
        # Update the experiment workspace with evaluator files
        evaluator_impl = self._generate_main_evaluation_implementation(exp.pending_tasks_list)
        exp.experiment_workspace.inject_files(evaluate.py=evaluator_impl)
        
        logger.info("Completed object detection evaluator development")
        return exp

    def _generate_evaluator_code(self, task: ObjectDetectionTask) -> str:
        """Generate evaluation code for object detection using COCO metrics"""
        evaluator_template = '''
import torch
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import json
import os
from typing import List, Dict, Any
import matplotlib.pyplot as plt
import seaborn as sns

class ObjectDetectionEvaluator:
    """
    Object Detection Evaluator
    Evaluates model performance using COCO metrics
    """
    def __init__(self, model, test_loader, coco_gt_path, output_dir="./eval_results"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.test_loader = test_loader
        self.coco_gt = COCO(coco_gt_path)  # Ground truth COCO annotation
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Results storage
        self.predictions = []
        self.image_ids = []
        
    def evaluate(self):
        """
        Evaluate the model on test dataset
        """
        self.model.eval()
        self.predictions = []
        
        print("Starting evaluation...")
        
        with torch.no_grad():
            for i, (images, targets) in enumerate(self.test_loader):
                # Move images to device
                images = [img.to(self.device) for img in images]
                
                # Get predictions
                outputs = self.model(images)
                
                # Process predictions
                self._process_predictions(outputs, targets, i)
                
                if i % 10 == 0:
                    print(f"Processed {i} batches...")
        
        # Save predictions in COCO format
        self._save_predictions()
        
        # Evaluate using COCO API
        results = self._compute_coco_metrics()
        
        # Generate evaluation report
        self._generate_report(results)
        
        return results
    
    def _process_predictions(self, outputs, targets, batch_idx):
        """
        Process model outputs and convert to COCO format
        """
        for j, output in enumerate(outputs):
            # Extract predictions
            boxes = output['boxes'].cpu().numpy()
            scores = output['scores'].cpu().numpy()
            labels = output['labels'].cpu().numpy()
            
            # Get original image ID from targets if available
            image_id = int(targets[j]['image_id'].item()) if 'image_id' in targets[j] else batch_idx * len(outputs) + j
            
            # Convert predictions to COCO format
            for box, score, label in zip(boxes, scores, labels):
                # Format: [x, y, width, height]
                coco_box = [
                    float(box[0]),  # x
                    float(box[1]),  # y
                    float(box[2] - box[0]),  # width
                    float(box[3] - box[1])   # height
                ]
                
                prediction = {
                    "image_id": image_id,
                    "category_id": int(label),
                    "bbox": coco_box,
                    "score": float(score)
                }
                
                self.predictions.append(prediction)
    
    def _save_predictions(self):
        """
        Save predictions in COCO format
        """
        pred_file = os.path.join(self.output_dir, "predictions.json")
        with open(pred_file, 'w') as f:
            json.dump(self.predictions, f)
        print(f"Predictions saved to {pred_file}")
    
    def _compute_coco_metrics(self):
        """
        Compute COCO evaluation metrics
        """
        # Load predictions
        coco_dt = self.coco_gt.loadRes(os.path.join(self.output_dir, "predictions.json"))
        
        # Initialize COCO evaluation object
        coco_eval = COCOeval(self.coco_gt, coco_dt, 'bbox')
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        
        # Extract metrics
        metrics = {
            "AP": coco_eval.stats[0],  # AP @ 0.5:0.95
            "AP_50": coco_eval.stats[1],  # AP @ 0.5
            "AP_75": coco_eval.stats[2],  # AP @ 0.75
            "AP_small": coco_eval.stats[3],  # AP for small objects
            "AP_medium": coco_eval.stats[4],  # AP for medium objects
            "AP_large": coco_eval.stats[5],  # AP for large objects
            "AR_1": coco_eval.stats[6],  # AR max 1
            "AR_10": coco_eval.stats[7],  # AR max 10
            "AR_100": coco_eval.stats[8],  # AR max 100
            "AR_small": coco_eval.stats[9],  # AR small
            "AR_medium": coco_eval.stats[10], # AR medium
            "AR_large": coco_eval.stats[11]  # AR large
        }
        
        return metrics
    
    def _generate_report(self, metrics: Dict[str, float]):
        """
        Generate evaluation report
        """
        report_path = os.path.join(self.output_dir, "evaluation_report.txt")
        
        with open(report_path, 'w') as f:
            f.write("Object Detection Evaluation Report\\n")
            f.write("=" * 50 + "\\n\\n")
            
            f.write("COCO Metrics:\\n")
            for metric_name, value in metrics.items():
                f.write(f"{metric_name}: {value:.4f}\\n")
            
            # Additional analysis
            f.write("\\nAnalysis:\\n")
            if metrics["AP"] > 0.5:
                f.write("- Model performance is good (AP > 0.5)\\n")
            else:
                f.write("- Model performance needs improvement (AP <= 0.5)\\n")
                
            if metrics["AP_50"] > 0.7:
                f.write("- Model performs well at IoU threshold 0.5\\n")
            else:
                f.write("- Model struggles with IoU threshold 0.5\\n")
                
            f.write("\\nRecommendations:\\n")
            if metrics["AP_small"] < metrics["AP_large"]:
                f.write("- Model performs better on large objects than small ones\\n")
                f.write("- Consider data augmentation for small objects\\n")
            if metrics["AP"] < 0.3:
                f.write("- Consider architecture changes or hyperparameter tuning\\n")
        
        # Create visualization
        self._create_visualization(metrics)
        
        print(f"Evaluation report saved to {report_path}")
    
    def _create_visualization(self, metrics: Dict[str, float]):
        """
        Create visualization of evaluation metrics
        """
        # Create a bar chart of key metrics
        metric_names = ["AP", "AP_50", "AP_75", "AP_small", "AP_medium", "AP_large"]
        values = [metrics[name] for name in metric_names]
        
        plt.figure(figsize=(12, 6))
        sns.barplot(x=metric_names, y=values)
        plt.title("Object Detection Performance Metrics")
        plt.ylabel("Score")
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for i, v in enumerate(values):
            plt.text(i, v + 0.01, f"{v:.3f}", ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "metrics_chart.png"))
        plt.close()
        
        print("Metrics visualization saved.")

'''
        return evaluator_template

    def _generate_main_evaluation_implementation(self, pending_tasks_list) -> str:
        """Generate main evaluation implementation file"""
        evaluation_impl = '''
"""
Main Object Detection Evaluation Script
Generated by RD-Agent
"""
import torch
import argparse
import yaml
from torch.utils.data import DataLoader
from datasets.coco_dataset import COCODataset  # Custom COCO dataset loader
from model import build_model
from evaluator import ObjectDetectionEvaluator

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Object Detection Model")
    parser.add_argument("--model-path", type=str, required=True, help="Path to trained model")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    parser.add_argument("--dataset-path", type=str, required=True, help="Path to COCO dataset")
    parser.add_argument("--output-dir", type=str, default="./eval_output", help="Output directory")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Load configuration
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    # Load model
    model = build_model(config["model"])
    checkpoint = torch.load(args.model_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    # Set up test dataset
    test_dataset = COCODataset(
        root=os.path.join(args.dataset_path, "val2017"), 
        annFile=os.path.join(args.dataset_path, "annotations", "instances_val2017.json"),
        transforms=get_transform(train=False)
    )
    
    # Set up data loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,  # Batch size must be 1 for evaluation
        shuffle=False,
        num_workers=config.get("num_workers", 4),
        collate_fn=collate_fn
    )
    
    # Set up evaluator
    evaluator = ObjectDetectionEvaluator(
        model=model,
        test_loader=test_loader,
        coco_gt_path=os.path.join(args.dataset_path, "annotations", "instances_val2017.json"),
        output_dir=args.output_dir
    )
    
    # Run evaluation
    results = evaluator.evaluate()
    
    print("Evaluation completed!")
    print(f"Final AP: {results['AP']:.4f}")
    print(f"AP@0.5: {results['AP_50']:.4f}")

def get_transform(train):
    """Get data transformations"""
    transforms = []
    transforms.append(T.ToTensor())
    return T.Compose(transforms)

def collate_fn(batch):
    """Collate function for batching images and targets"""
    return tuple(zip(*batch))

if __name__ == "__main__":
    main()

'''
        return evaluation_impl