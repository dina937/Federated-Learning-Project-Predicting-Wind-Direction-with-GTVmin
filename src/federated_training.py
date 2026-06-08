"""
federated_training.py
======================
Wrapper module for federated training components.

This module re-exports the main trainer class for backward compatibility.
New code should use: from trainer import GTVMinTrainer

Legacy usage (deprecated):
    from federated_training import FederatedTrainer
    
Recommended usage:
    from trainer import GTVMinTrainer
"""

# Import trainer for backward compatibility
from .trainer import GTVMinTrainer as FederatedTrainer

__all__ = ['FederatedTrainer']

