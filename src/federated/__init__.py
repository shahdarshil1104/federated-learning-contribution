"""
Federated Learning components:
- FedAvg aggregation
- Local client training
- Contribution estimation (Leave-One-Out)
- Evaluation utilities
"""

from .fedavg import fedavg
from .local_training import local_train
from .contribution_loo import contribution_estimation_loo
from .evaluation import evaluate

__all__ = [
    "fedavg",
    "local_train",
    "contribution_estimation_loo",
    "evaluate",
]
