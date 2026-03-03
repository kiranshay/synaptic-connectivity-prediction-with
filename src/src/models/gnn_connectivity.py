```python
"""
Graph Neural Network for synaptic connectivity prediction
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

class GraphAttentionEncoder(nn.Module):
    """Graph Attention Network encoder for neuron morphology"""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        
        # Graph attention layers
        self.gat_layers = nn.ModuleList()
        
        # First layer
        self.gat_layers.append(
            GATConv(input_dim, hidden_dim // num_heads, heads=num_heads, dropout=dropout)
        )
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.gat_layers.append(
                GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads, dropout=dropout)
            )
        
        # Final layer
        self.gat_layers.append(
            GATConv(hidden_dim, hidden_dim, heads=1, dropout=dropout)
        )
        
        # Layer normalization
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through GAT encoder
        
        Args:
            x: Node features [num_nodes, input_dim]
            edge_index: Edge indices [2, num_edges]
            
        Returns:
            Node