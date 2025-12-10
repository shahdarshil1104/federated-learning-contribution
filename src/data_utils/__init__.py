"""
Data loading utilities for CIFAR-10 including IID and Non-IID partitioning.
"""

from .cifar_loader import get_cifar10_dataloaders

__all__ = ["get_cifar10_dataloaders"]
