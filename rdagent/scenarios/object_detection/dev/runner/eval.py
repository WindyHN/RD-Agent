"""
Object Detection Runner
Executes the object detection pipeline and evaluates results
"""
from rdagent.core.evaluation import Runner
from rdagent.scenarios.object_detection.experiment.experiment import ObjectDetectionExperiment
from rdagent.scenarios.object_detection import ObjectDetectionScenario
from rdagent.log import rdagent_logger as logger
import os
import subprocess
import sys
from pathlib import Path


class ObjectDetectionRunner(Runner):
    """Runner for object detection experiments"""
    
    def __init__(self, scen: ObjectDetectionScenario):
        super().__init__(scen)
        self.scen: ObjectDetectionScenario = scen

    def run(self, exp: ObjectDetectionExperiment) -> ObjectDetectionExperiment:
        """
        Run the object detection experiment
        This executes the training and evaluation pipeline
        """
        logger.info("Running object detection experiment...")
        
        # Set up execution environment
        workspace_path = exp.experiment_workspace.workspace_path
        logger.info(f"Running in workspace: {workspace_path}")
        
        # Check if required files exist
        required_files = ["train.py", "model.py", "datasets/coco_dataset.py"]
        missing_files = []
        
        for file in required_files:
            file_path = workspace_path / file
            if not file_path.exists():
                missing_files.append(str(file_path))
        
        if missing_files:
            logger.error(f"Missing required files: {missing_files}")
            exp.result = {"status": "error", "message": f"Missing files: {missing_files}"}
            return exp
        
        # Execute training
        try:
            # Run the training script
            train_cmd = [
                sys.executable, "train.py",
                "--config", "config.yaml",  # assuming config file exists
                "--dataset-path", str(self.scen.dataset_path)
            ]
            
            logger.info(f"Executing training command: {' '.join(train_cmd)}")
            
            result = subprocess.run(
                train_cmd,
                cwd=workspace_path,
                capture_output=True,
                text=True,
                timeout=3600  # 1 hour timeout
            )
            
            if result.returncode == 0:
                logger.info("Training completed successfully")
                
                # Run evaluation if training was successful
                eval_result = self._run_evaluation(exp, workspace_path)
                
                exp.result = {
                    "status": "success",
                    "train_output": result.stdout,
                    "train_error": result.stderr,
                    "eval_results": eval_result
                }
            else:
                logger.error(f"Training failed with return code {result.returncode}")
                exp.result = {
                    "status": "error",
                    "train_output": result.stdout,
                    "train_error": result.stderr,
                    "return_code": result.returncode
                }
        
        except subprocess.TimeoutExpired:
            logger.error("Training timed out")
            exp.result = {
                "status": "error",
                "message": "Training timed out after 1 hour"
            }
        except Exception as e:
            logger.error(f"Error running object detection experiment: {e}")
            exp.result = {
                "status": "error",
                "message": str(e)
            }
        
        return exp

    def _run_evaluation(self, exp: ObjectDetectionExperiment, workspace_path: Path):
        """
        Run evaluation on the trained model
        """
        logger.info("Running evaluation...")
        
        try:
            # Run the evaluation script
            eval_cmd = [
                sys.executable, "evaluate.py",
                "--model-path", "output/best_model.pth",  # assuming model saved here
                "--config", "config.yaml",
                "--dataset-path", str(self.scen.dataset_path)
            ]
            
            logger.info(f"Executing evaluation command: {' '.join(eval_cmd)}")
            
            result = subprocess.run(
                eval_cmd,
                cwd=workspace_path,
                capture_output=True,
                text=True,
                timeout=1800  # 30 minutes timeout
            )
            
            if result.returncode == 0:
                logger.info("Evaluation completed successfully")
                return {
                    "status": "success",
                    "output": result.stdout,
                    "error": result.stderr
                }
            else:
                logger.error(f"Evaluation failed with return code {result.returncode}")
                return {
                    "status": "error",
                    "output": result.stdout,
                    "error": result.stderr,
                    "return_code": result.returncode
                }
                
        except subprocess.TimeoutExpired:
            logger.error("Evaluation timed out")
            return {
                "status": "error",
                "message": "Evaluation timed out after 30 minutes"
            }
        except Exception as e:
            logger.error(f"Error running evaluation: {e}")
            return {
                "status": "error",
                "message": str(e)
            }