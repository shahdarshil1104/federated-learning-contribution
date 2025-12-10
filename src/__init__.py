"""
Unified import layer for the Federated Learning Contribution project.

This file exposes the project's most important components at the top level,
so users can import everything directly from `src` without diving into
submodules.

Example:
    from src import (
        SimpleCNN,
        get_cifar10_dataloaders,
        federated_training,
        contribution_estimation_loo,
        fedavg,
        local_train,
        evaluate,
        get_device,
    )
"""

# Models
from .models.cnn import SimpleCNN

# Data loading
from .data_utils.cifar_loader import get_cifar10_dataloaders

# Federated learning modules
from .federated.fedavg import fedavg
from .federated.local_training import local_train
from .federated.contribution_loo import contribution_estimation_loo
from .federated.evaluation import evaluate

# High-level training orchestration
from .training.trainer import federated_training

# Utility functions
from .utils.device import get_device

__all__ = [
    "SimpleCNN",
    "get_cifar10_dataloaders",
    "fedavg",
    "local_train",
    "contribution_estimation_loo",
    "evaluate",
    "federated_training",
    "get_device",
]
