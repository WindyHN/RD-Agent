"""
Object Detection Main Loop
Implements the complete pipeline for object detection tasks
"""
from rdagent.core.evolving_agent import EvolvingAgent
from rdagent.core.evolving_framework import EvolvingFramework
from rdagent.scenarios.object_detection import ObjectDetectionScenario
from rdagent.scenarios.object_detection.experiment.experiment import ObjectDetectionExperiment
from rdagent.scenarios.object_detection.proposal import ObjectDetectionExperimentGenerator
from rdagent.scenarios.object_detection.dev import (
    ObjectDetectionModelCoder,
    ObjectDetectionTrainerCoder,
    ObjectDetectionEvaluatorCoder,
    ObjectDetectionDataLoaderCoder
)
from rdagent.log import rdagent_logger as logger


class ObjectDetectionEvolvingFramework(EvolvingFramework):
    """Evolving framework for object detection tasks"""
    
    def __init__(self, scen: ObjectDetectionScenario):
        super().__init__(scen)
        self.scen = scen
        
        # Initialize components
        self.experiment_generator = ObjectDetectionExperimentGenerator(scen)
        
        # Initialize developers
        self.model_coder = ObjectDetectionModelCoder(scen)
        self.trainer_coder = ObjectDetectionTrainerCoder(scen)
        self.evaluator_coder = ObjectDetectionEvaluatorCoder(scen)
        self.data_loader_coder = ObjectDetectionDataLoaderCoder(scen)
    
    def develop(self, exp: ObjectDetectionExperiment) -> ObjectDetectionExperiment:
        """
        Develop the object detection experiment through multiple components
        """
        logger.info("Starting object detection development cycle...")
        
        # Process each task in the experiment
        for i, task in enumerate(exp.sub_tasks):
            logger.info(f"Processing task: {task.name} (Type: {task.task_type})")
            
            # Route to appropriate developer based on task type
            if task.task_type == "model_design":
                exp = self.model_coder.develop(exp)
            elif task.task_type == "training":
                exp = self.trainer_coder.develop(exp)
            elif task.task_type == "evaluation":
                exp = self.evaluator_coder.develop(exp)
            elif task.task_type == "data_loader":
                exp = self.data_loader_coder.develop(exp)
            else:
                logger.warning(f"Unknown task type: {task.task_type}, skipping...")
        
        logger.info("Completed object detection development cycle")
        return exp


def run_object_detection_task(dataset_path: str, config_path: str = None):
    """
    Main function to run object detection task
    """
    logger.info(f"Starting object detection task for dataset: {dataset_path}")
    
    # Initialize scenario
    scenario = ObjectDetectionScenario(dataset_path=dataset_path, config_path=config_path)
    
    # Initialize the evolving framework
    framework = ObjectDetectionEvolvingFramework(scen=scenario)
    
    # Initialize the evolving agent
    agent = EvolvingAgent(framework=framework)
    
    # Run the evolution process
    final_result = agent.evolving()
    
    logger.info("Object detection task completed!")
    return final_result


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run Object Detection Task with RD-Agent")
    parser.add_argument("--dataset-path", type=str, required=True, 
                        help="Path to COCO format dataset")
    parser.add_argument("--config-path", type=str, default=None,
                        help="Path to configuration file")
    
    args = parser.parse_args()
    
    result = run_object_detection_task(
        dataset_path=args.dataset_path,
        config_path=args.config_path
    )
    
    print("Object Detection Task Completed!")
    print(f"Result: {result}")