"""
Object Detection Trainer Coder
Handles the training pipeline for object detection models
"""
from rdagent.core.developer import Developer
from rdagent.scenarios.object_detection.experiment.experiment import ObjectDetectionExperiment, ObjectDetectionTask
from rdagent.scenarios.object_detection import ObjectDetectionScenario
from rdagent.log import rdagent_logger as logger


class ObjectDetectionTrainerCoder(Developer):
    """Developer for object detection training pipeline"""
    
    def __init__(self, scen: ObjectDetectionScenario):
        super().__init__(scen)
        self.scen: ObjectDetectionScenario = scen

    def develop(self, exp: ObjectDetectionExperiment) -> ObjectDetectionExperiment:
        """
        Develop the training pipeline for object detection
        This includes training loop, hyperparameter tuning, and optimization
        """
        logger.info("Starting object detection trainer development...")
        
        # Iterate through sub-tasks to implement the trainer
        for i, task in enumerate(exp.sub_tasks):
            if task.task_type == "training":
                logger.info(f"Implementing training task: {task.name}")
                
                # Generate PyTorch training code for object detection
                trainer_code = self._generate_trainer_code(task)
                
                # Add the trainer code to the workspace
                if exp.sub_workspace_list[i] is None:
                    exp.sub_workspace_list[i] = exp.experiment_workspace.copy()
                
                exp.sub_workspace_list[i].inject_files(trainer_py=trainer_code)
        
        # Update the experiment workspace with trainer files
        trainer_impl = self._generate_main_training_implementation(exp.pending_tasks_list)
        exp.experiment_workspace.inject_files(train.py=trainer_impl)
        
        logger.info("Completed object detection trainer development")
        return exp

    def _generate_trainer_code(self, task: ObjectDetectionTask) -> str:
        """Generate PyTorch training code for object detection"""
        trainer_template = '''
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as T
from tqdm import tqdm
import os
import json
import numpy as np
from datetime import datetime

class ObjectDetectionTrainer:
    """
    Object Detection Trainer
    Handles the training loop, validation, and model optimization
    """
    def __init__(self, model, train_loader, val_loader, config):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Training configuration
        self.epochs = config.get("epochs", 10)
        self.learning_rate = config.get("learning_rate", 0.001)
        self.weight_decay = config.get("weight_decay", 1e-4)
        self.momentum = config.get("momentum", 0.9)
        
        # Optimizer and scheduler
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = optim.SGD(
            params, 
            lr=self.learning_rate,
            momentum=self.momentum,
            weight_decay=self.weight_decay
        )
        
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer, 
            step_size=config.get("lr_step_size", 3),
            gamma=config.get("lr_gamma", 0.1)
        )
        
        # Logging setup
        self.log_dir = config.get("log_dir", "./logs")
        os.makedirs(self.log_dir, exist_ok=True)
        self.log_file = os.path.join(self.log_dir, f"training_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
        
        # Metrics tracking
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float("inf")
        
    def train_epoch(self):
        """
        Train the model for one epoch
        """
        self.model.train()
        total_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc="Training")
        for batch_idx, (images, targets) in enumerate(pbar):
            # Move images and targets to device
            images = [img.to(self.device) for img in images]
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            loss_dict = self.model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            # Backward pass
            losses.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Update weights
            self.optimizer.step()
            
            total_loss += losses.item()
            
            # Update progress bar
            pbar.set_postfix({"Loss": f"{losses.item():.4f}"})
        
        avg_loss = total_loss / len(self.train_loader)
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    def validate(self):
        """
        Validate the model
        """
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for images, targets in self.val_loader:
                # Move images and targets to device
                images = [img.to(self.device) for img in images]
                targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
                
                # Forward pass
                loss_dict = self.model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                
                total_loss += losses.item()
        
        avg_loss = total_loss / len(self.val_loader)
        self.val_losses.append(avg_loss)
        
        return avg_loss
    
    def train(self):
        """
        Main training loop
        """
        for epoch in range(self.epochs):
            print(f"Epoch {epoch+1}/{self.epochs}")
            
            # Training phase
            train_loss = self.train_epoch()
            
            # Validation phase
            val_loss = self.validate()
            
            # Log results
            log_entry = f"Epoch {epoch+1}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}"
            print(log_entry)
            self._write_log(log_entry)
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(f"best_model.pth")
            
            # Learning rate scheduling
            self.scheduler.step()
            
            # Save checkpoint every few epochs
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch+1}.pth")
        
        # Save final model
        self.save_checkpoint("final_model.pth")
        print("Training completed!")
        
    def save_checkpoint(self, filename):
        """
        Save model checkpoint
        """
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "best_val_loss": self.best_val_loss,
        }
        
        checkpoint_path = os.path.join(self.log_dir, filename)
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")
    
    def _write_log(self, message):
        """
        Write log message to file
        """
        with open(self.log_file, "a") as f:
            f.write(message + "\\n")

'''
        return trainer_template

    def _generate_main_training_implementation(self, pending_tasks_list) -> str:
        """Generate main training implementation file"""
        training_impl = '''
"""
Main Object Detection Training Script
Generated by RD-Agent
"""
import torch
import argparse
import yaml
from torch.utils.data import DataLoader
from datasets.coco_dataset import COCODataset  # Custom COCO dataset loader
from model import build_model
from trainer import ObjectDetectionTrainer

def parse_args():
    parser = argparse.ArgumentParser(description="Train Object Detection Model")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    parser.add_argument("--dataset-path", type=str, required=True, help="Path to COCO dataset")
    parser.add_argument("--output-dir", type=str, default="./output", help="Output directory")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Load configuration
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)
    
    # Set up datasets
    train_dataset = COCODataset(
        root=os.path.join(args.dataset_path, "train2017"),
        annFile=os.path.join(args.dataset_path, "annotations", "instances_train2017.json"),
        transforms=get_transform(train=True)
    )
    
    val_dataset = COCODataset(
        root=os.path.join(args.dataset_path, "val2017"), 
        annFile=os.path.join(args.dataset_path, "annotations", "instances_val2017.json"),
        transforms=get_transform(train=False)
    )
    
    # Set up data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.get("batch_size", 4),
        shuffle=True,
        num_workers=config.get("num_workers", 4),
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=config.get("num_workers", 4),
        collate_fn=collate_fn
    )
    
    # Build model
    model = build_model(config["model"])
    
    # Set up trainer
    trainer = ObjectDetectionTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config["training"]
    )
    
    # Start training
    trainer.train()

def get_transform(train):
    """Get data transformations"""
    transforms = []
    transforms.append(T.ToTensor())
    if train:
        transforms.append(T.RandomHorizontalFlip(0.5))
    return T.Compose(transforms)

def collate_fn(batch):
    """Collate function for batching images and targets"""
    return tuple(zip(*batch))

if __name__ == "__main__":
    main()

'''
        return training_impl