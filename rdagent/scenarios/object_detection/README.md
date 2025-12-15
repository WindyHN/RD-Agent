# Object Detection Scenario for RD-Agent

This module implements an object detection scenario for RD-Agent, designed to work with COCO format datasets. The system automatically handles network design, training, evaluation, and optimization of object detection models.

## Features

- **COCO Dataset Support**: Full support for COCO format datasets with automatic parsing and analysis
- **PyTorch Implementation**: Models built using PyTorch with torchvision components
- **Automatic Architecture Design**: Generates appropriate object detection architectures (Faster R-CNN, etc.)
- **Training Pipeline**: Complete training pipeline with hyperparameter optimization
- **COCO Evaluation Metrics**: Implements standard COCO metrics (AP, AR, etc.)
- **Iterative Optimization**: Supports iterative model improvement based on evaluation feedback

## Architecture

The object detection scenario consists of several key components:

### 1. Scenario (`scen/`)
- Analyzes COCO datasets to extract category information, image counts, etc.
- Provides task background and configuration

### 2. Experiment (`experiment/`)
- Defines object detection tasks (data loading, model design, training, evaluation)
- Manages experiment state and results

### 3. Developers (`dev/`)
- **Model Coder**: Generates object detection model architectures
- **Trainer Coder**: Creates training pipelines with optimization
- **Evaluator Coder**: Implements evaluation with COCO metrics
- **Data Loader Coder**: Handles COCO dataset loading and preprocessing

### 4. Proposal Generation (`proposal/`)
- Generates experiments based on dataset characteristics
- Creates task plans for development

### 5. Runner (`dev/runner/`)
- Executes the complete object detection pipeline
- Handles training and evaluation execution

## Usage

To run an object detection task:

```bash
python -m rdagent.app.object_detection.loop --dataset-path /path/to/coco/dataset
```

The dataset should follow COCO format with:
- Image files in subdirectories (e.g., `train2017/`, `val2017/`)
- Annotation files in JSON format (e.g., `annotations/instances_train2017.json`)

## Configuration

The system can be configured via the `conf.py` file or environment variables with the `OD_RD_` prefix.

## Output

The system generates:
- Trained models in PyTorch format
- Evaluation reports with COCO metrics
- Training logs and performance metrics
- Iterative improvement suggestions

## Supported Models

Currently supports:
- Faster R-CNN with ResNet backbones
- Configurable number of classes
- Customizable hyperparameters

## Evaluation Metrics

The system computes standard COCO evaluation metrics:
- AP (Average Precision) @ IoU 0.5:0.95
- AP @ IoU 0.5
- AP @ IoU 0.75
- AP for small, medium, and large objects
- AR (Average Recall) metrics