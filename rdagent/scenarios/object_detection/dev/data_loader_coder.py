"""
Object Detection Data Loader Coder
Handles the data loading for COCO format datasets
"""
import os
from rdagent.core.developer import Developer
from rdagent.scenarios.object_detection.experiment.experiment import ObjectDetectionExperiment, ObjectDetectionTask
from rdagent.scenarios.object_detection import ObjectDetectionScenario
from rdagent.log import rdagent_logger as logger


class ObjectDetectionDataLoaderCoder(Developer):
    """Developer for object detection data loading"""
    
    def __init__(self, scen: ObjectDetectionScenario):
        super().__init__(scen)
        self.scen: ObjectDetectionScenario = scen

    def develop(self, exp: ObjectDetectionExperiment) -> ObjectDetectionExperiment:
        """
        Develop the data loading pipeline for object detection
        This includes COCO dataset handling, data preprocessing, and augmentation
        """
        logger.info("Starting object detection data loader development...")
        
        # Iterate through sub-tasks to implement the data loader
        for i, task in enumerate(exp.sub_tasks):
            if task.task_type == "data_loader":
                logger.info(f"Implementing data loader task: {task.name}")
                
                # Generate data loading code for object detection
                data_loader_code = self._generate_data_loader_code(task)
                
                # Add the data loader code to the workspace
                if exp.sub_workspace_list[i] is None:
                    exp.sub_workspace_list[i] = exp.experiment_workspace.copy()
                
                exp.sub_workspace_list[i].inject_files(coco_dataset_py=data_loader_code)
        
        # Update the experiment workspace with data loader files
        data_loader_impl = self._generate_main_data_loader_implementation(exp.pending_tasks_list)
        exp.experiment_workspace.inject_files(datasets/coco_dataset.py=data_loader_impl)
        
        logger.info("Completed object detection data loader development")
        return exp

    def _generate_data_loader_code(self, task: ObjectDetectionTask) -> str:
        """Generate data loading code for COCO format datasets"""
        data_loader_template = '''
import os
import torch
import torch.utils.data
import torchvision
from pycocotools.coco import COCO
import transforms as T
import numpy as np
from PIL import Image


class COCODataset(torch.utils.data.Dataset):
    def __init__(self, root, annFile, transforms=None):
        """
        COCO dataset loader
        :param root: Root directory where images are stored
        :param annFile: Path to COCO annotation file
        :param transforms: Optional transforms to be applied on images
        """
        self.root = root
        self.transforms = transforms
        self.coco = COCO(annFile)
        self.ids = list(sorted(self.coco.imgs.keys()))
        
        # Load category information
        self.coco_categories = sorted(self.coco.getCatIds())
        self.coco_id_to_category = {
            cat_id: idx + 1 for idx, cat_id in enumerate(self.coco_categories)
        }  # 0 is reserved for background
        self.category_to_coco_id = {
            idx + 1: cat_id for idx, cat_id in enumerate(self.coco_categories)
        }
        
    def _load_image(self, id):
        """Load image by ID"""
        path = self.coco.loadImgs(id)[0]["file_name"]
        return Image.open(os.path.join(self.root, path)).convert("RGB")

    def _load_target(self, id):
        """Load target annotations by image ID"""
        # Load annotations for the given image
        ann_ids = self.coco.getAnnIds(imgIds=id)
        annotations = self.coco.loadAnns(ann_ids)
        
        # Extract bounding boxes, labels, and other information
        boxes = []
        labels = []
        area = []
        iscrowd = []
        
        for ann in annotations:
            # Extract bounding box (x, y, width, height)
            bbox = ann["bbox"]
            # Convert to [x_min, y_min, x_max, y_max] format
            boxes.append([bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]])
            
            # Map COCO category ID to our category ID (starting from 1)
            cat_id = self.coco_id_to_category[ann["category_id"]]
            labels.append(cat_id)
            
            # Area of the bounding box
            area.append(ann["area"])
            
            # Is crowd annotation
            iscrowd.append(ann["iscrowd"])
        
        # Convert to tensors
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        area = torch.as_tensor(area, dtype=torch.float32)
        iscrowd = torch.as_tensor(iscrowd, dtype=torch.uint8)
        
        # Image ID
        image_id = torch.tensor([id])
        
        # Create target dictionary
        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": image_id,
            "area": area,
            "iscrowd": iscrowd,
        }
        
        return target

    def __getitem__(self, index):
        """
        Get a sample from the dataset
        :param index: Index of the sample
        :return: Tuple of (image, target)
        """
        id = self.ids[index]
        
        # Load image
        image = self._load_image(id)
        image = np.array(image)
        
        # Load target
        target = self._load_target(id)
        
        # Apply transforms if any
        if self.transforms is not None:
            image, target = self.transforms(image, target)
        
        return image, target

    def __len__(self):
        """Return the length of the dataset"""
        return len(self.ids)

    def get_num_classes(self):
        """Get the number of classes in the dataset"""
        return len(self.coco_categories) + 1  # +1 for background class


def get_transform(train):
    """
    Get data transformations
    :param train: Whether to get training transforms or validation transforms
    """
    transforms = []
    
    # Convert PIL image to tensor
    transforms.append(T.ToTensor())
    
    if train:
        # Random horizontal flip during training
        transforms.append(T.RandomHorizontalFlip(0.5))
        
        # Random affine transformations for data augmentation
        transforms.append(T.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)))
    
    return T.Compose(transforms)


def collate_fn(batch):
    """
    Collate function for DataLoader
    """
    return tuple(zip(*batch))


def get_coco_dataset(root, annFile, train=True):
    """
    Get COCO dataset with appropriate transforms
    :param root: Root directory of images
    :param annFile: Path to annotation file
    :param train: Whether to use training or validation transforms
    :return: COCODataset instance
    """
    transforms = get_transform(train)
    dataset = COCODataset(root=root, annFile=annFile, transforms=transforms)
    return dataset


def get_coco_dataloader(root, annFile, batch_size=4, train=True, num_workers=4):
    """
    Get COCO data loader
    :param root: Root directory of images
    :param annFile: Path to annotation file
    :param batch_size: Batch size
    :param train: Whether to use training or validation mode
    :param num_workers: Number of worker processes
    :return: DataLoader instance
    """
    dataset = get_coco_dataset(root, annFile, train)
    
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    
    return data_loader

'''
        return data_loader_template

    def _generate_main_data_loader_implementation(self, pending_tasks_list) -> str:
        """Generate main data loader implementation file"""
        data_loader_impl = '''
"""
Main COCO Dataset Implementation for Object Detection
Generated by RD-Agent
"""
import os
import torch
from torch.utils.data import DataLoader
from .coco_dataset import COCODataset, get_transform, collate_fn


class COCODataModule:
    """
    COCO Data Module that handles train/validation/test data loading
    """
    def __init__(self, data_dir, annotation_dir, batch_size=4, num_workers=4):
        self.data_dir = data_dir
        self.annotation_dir = annotation_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        
        # Dataset paths
        self.train_img_dir = os.path.join(data_dir, "train2017")
        self.val_img_dir = os.path.join(data_dir, "val2017")
        self.test_img_dir = os.path.join(data_dir, "test2017")  # if available
        
        self.train_ann_file = os.path.join(annotation_dir, "instances_train2017.json")
        self.val_ann_file = os.path.join(annotation_dir, "instances_val2017.json")
        self.test_ann_file = os.path.join(annotation_dir, "image_info_test-dev2017.json")  # if available
    
    def get_train_dataset(self):
        """Get training dataset"""
        transform = get_transform(train=True)
        return COCODataset(
            root=self.train_img_dir,
            annFile=self.train_ann_file,
            transforms=transform
        )
    
    def get_val_dataset(self):
        """Get validation dataset"""
        transform = get_transform(train=False)
        return COCODataset(
            root=self.val_img_dir,
            annFile=self.val_ann_file,
            transforms=transform
        )
    
    def get_test_dataset(self):
        """Get test dataset if available"""
        if os.path.exists(self.test_ann_file):
            transform = get_transform(train=False)
            return COCODataset(
                root=self.test_img_dir,
                annFile=self.test_ann_file,
                transforms=transform
            )
        else:
            print("Test annotations not found, returning None")
            return None
    
    def get_train_dataloader(self):
        """Get training data loader"""
        dataset = self.get_train_dataset()
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=collate_fn
        )
    
    def get_val_dataloader(self):
        """Get validation data loader"""
        dataset = self.get_val_dataset()
        return DataLoader(
            dataset,
            batch_size=1,  # Usually batch size 1 for object detection evaluation
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_fn
        )
    
    def get_test_dataloader(self):
        """Get test data loader if available"""
        dataset = self.get_test_dataset()
        if dataset is not None:
            return DataLoader(
                dataset,
                batch_size=1,
                shuffle=False,
                num_workers=self.num_workers,
                collate_fn=collate_fn
            )
        else:
            return None
    
    def get_num_classes(self):
        """Get number of classes in the dataset"""
        # Load validation dataset to get class info (it's the same as train)
        val_dataset = self.get_val_dataset()
        return val_dataset.get_num_classes()

'''
        return data_loader_impl