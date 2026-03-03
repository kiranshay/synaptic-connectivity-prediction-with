```python
"""
Configuration settings for Synaptic Connectivity Prediction with GNNs
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import torch

@dataclass
class ModelConfig:
    """Graph Neural Network model configuration"""
    # Node features (morphology-based)
    node_feature_dim: int = 64  # Extracted morphological features per node
    edge_feature_dim: int = 32  # Distance, angle, etc.
    
    # Graph attention network
    hidden_dim: int = 128
    num_attention_heads: int = 8
    num_gat_layers: int = 3
    dropout_rate: float = 0.2
    
    # Graph construction
    k_nearest_neighbors: int = 10  # For initial graph construction
    max_connection_distance: float = 500.0  # micrometers
    
    # Edge prediction
    edge_predictor_dims: List[int] = None
    
    # Output
    num_classes: int = 2  # Connected (1) vs Not Connected (0)
    
    def __post_init__(self):
        if self.edge_predictor_dims is None:
            self.edge_predictor_dims = [256, 128, 64]

@dataclass
class DataConfig:
    """Data processing configuration"""
    data_dir: str = "data/"
    cache_dir: str = "data/cache/"
    neuromorpho_api_url: str = "http://neuromorpho.org/api/"
    
    # Morphology processing
    resample_step_size: float = 1.0  # micrometers
    min_segment_length: float = 0.5  # micrometers
    max_neurons_per_graph: int = 50
    
    # Feature extraction
    compartment_types: List[str] = None  # soma, axon, dendrite
    morphometric_features: List[str] = None
    
    # Graph construction
    spatial_binning_size: float = 10.0  # micrometers
    overlap_threshold: float = 2.0  # micrometers for potential synapses
    
    # Data splits
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    
    random_seed: int = 42
    
    def __post_init__(self):
        if self.compartment_types is None:
            self.compartment_types = ["soma", "axon", "dendrite", "apical"]
        
        if self.morphometric_features is None:
            self.morphometric_features = [
                "length", "surface_area", "volume", "diameter",
                "tortuosity", "branching_angle", "path_distance",
                "euclidean_distance", "bifurcations", "terminations"
            ]

@dataclass
class TrainingConfig:
    """Training configuration"""
    batch_size: int = 4  # Graphs per batch
    learning_rate: float = 1e-3
    num_epochs: int = 200
    weight_decay: float = 1e-4
    
    # Class imbalance handling
    pos_weight: float = 10.0  # Weight for positive (connected) class
    focal_loss_alpha: float = 0.25
    focal_loss_gamma: float = 2.0
    
    # Scheduler
    scheduler_step_size: int = 50
    scheduler_gamma: float = 0.5
    early_stopping_patience: int = 20
    
    # Evaluation
    eval_every_n_epochs: int = 5
    save_predictions: bool = True
    
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
```
