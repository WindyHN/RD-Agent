"""
Object Detection Experiment Generator
Generates experiments for object detection tasks
"""
from rdagent.core.proposal import ExperimentGenerator
from rdagent.scenarios.object_detection.experiment.experiment import ObjectDetectionExperiment, ObjectDetectionTask, COMPONENT
from rdagent.scenarios.object_detection import ObjectDetectionScenario
from rdagent.log import rdagent_logger as logger


class ObjectDetectionExperimentGenerator(ExperimentGenerator):
    """Generate experiments for object detection tasks"""
    
    def __init__(self, scen: ObjectDetectionScenario):
        super().__init__(scen)
        self.scen: ObjectDetectionScenario = scen

    def generate(self) -> ObjectDetectionExperiment:
        """
        Generate an experiment for object detection
        This includes creating tasks for model design, training, evaluation, etc.
        """
        logger.info("Generating object detection experiment...")
        
        # Define the tasks needed for object detection
        tasks = []
        
        # 1. Data loading task
        data_load_task = ObjectDetectionTask(
            name="coco_data_loader",
            description="Implement COCO dataset loader with proper data augmentation",
            task_type="data_loader"
        )
        tasks.append(data_load_task)
        
        # 2. Model design task
        model_task = ObjectDetectionTask(
            name="object_detection_model",
            description="Design object detection model architecture (e.g., Faster R-CNN, YOLO, etc.)",
            task_type="model_design"
        )
        tasks.append(model_task)
        
        # 3. Training task
        training_task = ObjectDetectionTask(
            name="training_pipeline",
            description="Implement training pipeline with hyperparameter optimization",
            task_type="training"
        )
        tasks.append(training_task)
        
        # 4. Evaluation task
        eval_task = ObjectDetectionTask(
            name="coco_evaluation",
            description="Implement COCO evaluation metrics (AP, AR, etc.)",
            task_type="evaluation"
        )
        tasks.append(eval_task)
        
        # Create the experiment
        experiment = ObjectDetectionExperiment(
            scenario=self.scen,
            sub_tasks=tasks
        )
        
        # Create a basic plan for the experiment
        experiment.plan = {
            "data_loader": {
                "description": "Load COCO dataset with proper preprocessing",
                "priority": 1
            },
            "model_design": {
                "description": "Implement object detection model architecture",
                "priority": 2
            },
            "training": {
                "description": "Train the model with appropriate hyperparameters",
                "priority": 3
            },
            "evaluation": {
                "description": "Evaluate model performance using COCO metrics",
                "priority": 4
            }
        }
        
        logger.info(f"Generated experiment with {len(tasks)} tasks")
        return experiment