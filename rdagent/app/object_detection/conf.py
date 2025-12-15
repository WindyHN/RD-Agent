"""
Object Detection Configuration
"""
from pydantic_settings import BaseSettings
from rdagent.core.conf import ExtendedBaseSettings


class OD_RD_SETTING(ExtendedBaseSettings):
    # Dataset settings
    local_data_path: str = "./datasets"
    
    # Model settings
    default_model_backbone: str = "resnet50"
    num_classes: int = 91  # Default COCO classes + 1 (background)
    
    # Training settings
    default_batch_size: int = 4
    default_epochs: int = 10
    default_learning_rate: float = 0.001
    default_weight_decay: float = 1e-4
    
    # Evaluation settings
    eval_batch_size: int = 1  # Usually 1 for object detection
    
    # Output settings
    output_dir: str = "./output"
    log_dir: str = "./logs"
    model_save_dir: str = "./models"
    
    # Debug settings
    debug_mode: bool = False
    debug_dataset_path: str = "./debug_dataset"
    
    class Config:
        env_prefix = "OD_RD_"


OD_RD_SETTING = OD_RD_SETTING()