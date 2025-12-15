"""
Object Detection Experiment Implementation
"""
from typing import Literal
from rdagent.core.experiment import Experiment, FBWorkspace, Task, UserInstructions
from rdagent.core.scenario import Scenario


COMPONENT = Literal["DataLoader", "Model", "Trainer", "Evaluator", "Config"]

class ObjectDetectionTask(Task):
    """Task for object detection components"""
    
    def __init__(self, name: str, version: int = 1, description: str = "", task_type: str = "general") -> None:
        super().__init__(name, version, description)
        self.task_type = task_type  # e.g., "model_design", "training", "evaluation"

    def get_task_information(self) -> str:
        return f"Object Detection Task: {self.name}\nType: {self.task_type}\nDescription: {self.description}"


class ObjectDetectionExperiment(Experiment[ObjectDetectionTask, FBWorkspace, FBWorkspace]):
    """Experiment for object detection tasks"""
    
    def __init__(self, scenario: Scenario, pending_tasks_list: list = None, hypothesis_candidates: list = None, *args, **kwargs) -> None:
        super().__init__(sub_tasks=[], *args, **kwargs)
        
        self.scenario = scenario  # ObjectDetectionScenario
        self.pending_tasks_list = pending_tasks_list or []
        self.hypothesis_candidates = hypothesis_candidates
        
        # Initialize experiment workspace
        self.experiment_workspace = FBWorkspace()
        
        # Results tracking
        self.training_metrics = {}
        self.evaluation_results = {}
        self.model_performance = {}
        
        # Status tracking
        self.format_check_result = None

    def set_user_instructions(self, user_instructions: UserInstructions | None):
        """Set user instructions for the experiment"""
        super().set_user_instructions(user_instructions)
        if user_instructions is None:
            return
        for task_list in self.pending_tasks_list:
            for task in task_list:
                task.user_instructions = user_instructions

    def is_ready_to_run(self) -> bool:
        """Check if the experiment is ready to run"""
        return (
            self.experiment_workspace is not None 
            and "train.py" in self.experiment_workspace.file_dict
        )

    def set_local_selection(self, local_selection: tuple[int, ...]) -> None:
        """Set local selection for the experiment"""
        self.local_selection = local_selection

    def update_metrics(self, metrics: dict) -> None:
        """Update training metrics"""
        self.training_metrics.update(metrics)

    def update_evaluation_results(self, results: dict) -> None:
        """Update evaluation results"""
        self.evaluation_results.update(results)

    def update_model_performance(self, performance: dict) -> None:
        """Update model performance metrics"""
        self.model_performance.update(performance)