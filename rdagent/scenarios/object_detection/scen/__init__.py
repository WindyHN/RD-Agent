"""
Object Detection Scenario Implementation
"""
import json
from pathlib import Path
from typing import Dict, Any, List
from pycocotools.coco import COCO

from rdagent.core.scenario import Scenario
from rdagent.log import rdagent_logger as logger


class ObjectDetectionScenario(Scenario):
    """
    Object Detection Scenario
    Handles object detection tasks with COCO format datasets.
    """
    
    def __init__(self, dataset_path: str, config_path: str = None) -> None:
        """
        Initialize the object detection scenario
        
        Args:
            dataset_path: Path to the COCO format dataset
            config_path: Optional configuration file for the detection task
        """
        self.dataset_path = Path(dataset_path)
        self.config_path = config_path
        
        # Load dataset information
        self._load_dataset_info()
        
    def _load_dataset_info(self):
        """Load information about the COCO dataset"""
        # Look for COCO annotation files
        annotation_files = list(self.dataset_path.glob("annotations/*.json"))
        
        if not annotation_files:
            # If no annotations directory, look for annotation files in the root
            annotation_files = list(self.dataset_path.glob("*.json"))
        
        if not annotation_files:
            raise FileNotFoundError(f"No COCO annotation files found in {self.dataset_path}")
        
        # Load the first annotation file to get dataset info
        ann_file = annotation_files[0]
        self.coco_api = COCO(str(ann_file))
        
        # Extract dataset information
        self.dataset_info = {
            "num_categories": len(self.coco_api.getCatIds()),
            "categories": self.coco_api.loadCats(self.coco_api.getCatIds()),
            "num_images": len(self.coco_api.getImgIds()),
            "annotation_file": str(ann_file)
        }
        
        logger.info(f"Loaded COCO dataset with {self.dataset_info['num_categories']} categories "
                   f"and {self.dataset_info['num_images']} images")
    
    @property
    def background(self) -> str:
        """Background information for the scenario"""
        bg = f"""
Object Detection Task using COCO Format Dataset
- Dataset Path: {self.dataset_path}
- Number of Categories: {self.dataset_info['num_categories']}
- Number of Images: {self.dataset_info['num_images']}
- Categories: {[cat['name'] for cat in self.dataset_info['categories'][:10]]}  # Show first 10 categories
"""
        return bg
    
    @property
    def rich_style_description(self) -> str:
        return f"Object Detection on {self.dataset_path.name} with {self.dataset_info['num_categories']} classes"
    
    def get_scenario_all_desc(self, eda_output=None) -> str:
        """Get the full description of the scenario"""
        desc = f"""
Object Detection Task
=====================

Dataset Information:
- Path: {self.dataset_path}
- Annotation File: {self.dataset_info['annotation_file']}
- Total Images: {self.dataset_info['num_images']}
- Total Categories: {self.dataset_info['num_categories']}

Categories:
"""
        for cat in self.dataset_info['categories']:
            desc += f"  - {cat['id']}: {cat['name']}\n"
        
        if eda_output:
            desc += f"\nEDA Output:\n{eda_output}"
        
        return desc