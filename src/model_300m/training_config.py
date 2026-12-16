from dataclasses import dataclass


@dataclass
class TrainingConfig:
    list_params: bool = True
    batch_size: int = 8
    learning_rate: float = 1e-3
    training_steps: int = 20
    log_interval: int = 10
    weight_decay: float = 0.1
