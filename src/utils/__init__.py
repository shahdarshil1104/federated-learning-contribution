"""
Utility modules such as device detection (CPU, CUDA, MPS).
"""

from .device import get_device

__all__ = ["get_device"]
