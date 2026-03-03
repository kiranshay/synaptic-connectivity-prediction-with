```python
"""
Graph dataset for synaptic connectivity prediction
"""
import os
import pickle
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data, Dataset
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Optional, Tuple
import logging
from pathlib import Path
from tqdm import tqdm

from .neuromorpho_loader import NeuroMorphoLoader, SWCParser

logger = logging.getLogger(__name__)

class SynapticConnectivityDataset(Dataset):
    """
    Dataset for synaptic connectivity prediction using morphology
    Creates graphs where nodes are neurons and edges represent potential synaptic connections
    """
    
    def __init__(
        self,
        root: str,
        cache_dir: str,
        split: str = "train",
        max_neurons_per_graph: int = 50,
        k_nearest_neighbors: int = 10,
        max_connection_distance: float = 500.0,
        transform=None,
        pre_transform=None
    ):
        """
        Initialize synaptic connectivity dataset
        
        Args:
            root: Root directory for data
            cache_dir: Cache directory for processed data
            split: Dataset split ("train", "val", "test") 
            max_neurons_per_graph: Maximum neurons per graph
            k_nearest_neighbors: K for initial graph construction
            max_connection_distance: Maximum distance for potential connections (μm)
            transform: Transform to apply to data
            pre_transform: Pre-transform to apply to data
        """
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.max_neurons_per_graph = max_neurons_per_graph
        self.k_nearest_neighbors = k_nearest_neighbors
        self.max_connection_distance = max_connection_distance
        
        # Initialize data loaders
        self.neuromorpho_loader = NeuroMorphoLoader(cache_dir)
        self.swc_parser = SWCParser()
        
        super().__init__(root, transform, pre_transform)
        
        # Load processed data
        self.data_list = self._load_processed_data()
        logger.info(f"Loaded {len(self.data_list)} graphs for {split} split")
    
    @property
    def processed_file_names(self) -> List[str]:
        """Names of processed files"""
        return [f'{self.split}_graphs.pkl']
    
    def _load_processed_data(self) -> List[Data]:
        """Load processed graph data"""
        processed_file = self.processed_dir / f'{self.split}_graphs.pkl'
        
        if processed_file.exists():
            with open(processed_file, 'rb') as f:
                return pickle.load(f)
        else:
            logger.info("Processing raw data...")
            self.process()
            with open(processed_file, 'rb') as f:
                return pickle.load(f)
    
    def download(self):
        """Download morphological data from NeuroMorpho.org"""
        logger.info("Downloading morphological data...")
        
        # Search for neurons from hippocampus and cortex
        regions_cells = [
            ("hippocampus", "pyramidal"),
            ("hippocampus", "interneuron"), 
            ("cortex", "pyramidal"),
            ("cortex", "interneuron")
        ]
        
        all_swc_files = []
        for region, cell_type in regions_cells:
            neurons_df = self.neuromorpho_loader.search_neurons(
                brain_region=region,
                cell_type=cell_type,
                species="mouse",
                limit=200
            )
            
            if not neurons_df.empty:
                swc_files = self.neuromorpho_loader.batch_download(neurons_df, max_neurons=50)
                all_swc_files.extend(swc_files)
        
        logger.info(f"Downloaded {len(all_swc_files)} morphologies")
        return all_swc_files
    
    def process(self):
        """Process raw morphological data into graphs"""
        # Download data if needed
        swc_files = list(self.cache_dir.glob("*.swc"))
        if len(swc_files) < 50:  # Download more if needed
            swc_files = self.download()
        
        # Parse morphologies and extract features
        neuron_data = []
        logger.info("Parsing SWC files and extracting features...")
        
        for swc_file in tqdm(swc_files, desc="Processing morphologies"):
            swc_df = self.swc_parser.parse_swc_file(swc_file)
            if not swc_df.empty:
                # Extract morphometric features
                features = self.swc_parser.extract_morphometrics(swc_df)
                
                # Get soma position (first point)
                soma_pos = swc_df.iloc[0][['x', 'y', 'z']].values
                
                neuron_data.append({
                    'file': swc_file,
                    'features': features,
                    'soma_position': soma_pos,
                    'swc_data': swc_df
                })
        
        if len(neuron_data) < 10:
            raise ValueError("Not enough morphologies loaded. Need at least 10.")
        
        # Create graphs
        graphs = self._create_connectivity_graphs(neuron_data)
        
        # Split data
        np.random.seed(42)
        np.random.shuffle(graphs)
        
        n_total = len(graphs)
        n_train = int(0.7 * n_total)
        n_val = int(0.15 * n_total)
        
        if self.split == "train":
            graph_subset = graphs[:n_train]
        elif self.split == "val":
            graph_subset = graphs[n_train:n_train+n_val]
        else:  # test
            graph_subset = graphs[n_train+n_val:]
        
        # Save processed data
        processed_file = self.processed_dir / f'{self.split}_graphs.pkl'
        os.makedirs(self.processed_dir, exist_ok=True)
        with open(processed_file, 'wb') as f:
            pickle.dump(graph_subset, f)
        
        logger.info(f"Processed {len(graph_subset)} graphs for {self.split} split")
    
    def _create_connectivity_graphs(self, neuron_data: List[Dict]) -> List[Data]:
        """Create graphs for connectivity prediction"""
        graphs = []
        
        # Standardize features
        feature_names = list(neuron_data[0]['features'].keys())
        feature_matrix = np.array([[n['features'][fname] for fname in feature_names] 
                                  for n in neuron_data])
        
        # Handle NaN values
        feature_matrix = np.nan_to_num(feature_matrix, nan=0.0)
        
        scaler = StandardScaler()
        feature_matrix = scaler.fit_transform(feature_matrix)
        
        # Create multiple graphs by sampling subsets of neurons
        n_graphs = max(10, len(neuron_data) // self.max_neurons_per_graph)
        
        for graph_idx in tqdm(range(n_graphs), desc="Creating graphs"):
            # Sample neurons for this graph
            n_neurons = min(self.max_neurons_per_graph, len(neuron_data))
            sampled_indices = np.random.choice(len(neuron_data), n_neurons, replace=False)
            
            # Get node features and positions
            node_features = feature_matrix[sampled_indices]
            node_positions = np.array([neuron_data[i]['soma_position'] for i in sampled_indices])
            
            # Create edges based on spatial proximity
            edges, edge_features, edge_labels = self._create_edges(
                node_positions, neuron_data, sampled_indices
            )
            
            if len(edges) == 0:
                continue
            
            # Create PyTorch Geometric Data object
            graph = Data(
                x=torch.tensor(node_features, dtype=torch.float),
                pos=torch.tensor(node_positions, dtype=torch.float),
                edge_index=torch.tensor(edges.T, dtype=torch.long),
                edge_attr=torch.tensor(edge_features, dtype=torch.float),
                edge_labels=torch.tensor(edge_labels, dtype=torch.long),
                num_nodes=n_neurons
            )
            
            graphs.append(graph)
        
        return graphs
    
    def _create_edges(
        self, 
        positions: np.ndarray,
        neuron_data: List[Dict], 
        indices: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Create edges between neurons based on spatial proximity and morphology
        
        Args:
            positions: Soma positions [n_neurons, 3]
            neuron_data: List of neuron data dictionaries
            indices: Indices of selected neurons
            
        Returns:
            edges: Edge indices [n_edges, 2]
            edge_features: Edge features [n_edges, feature_dim]
            edge_labels: Edge labels [n_edges] (1 = connected, 0 = not connected)
        """
        n_neurons = len(positions)
        edges = []
        edge_features = []
        edge_labels = []
        
        # Find potential connections using k-NN
        nbrs = NearestNeighbors(n_neighbors=min(self.k_nearest_neighbors, n_neurons-1))
        nbrs.fit(positions)
        
        for i in range(n_neurons):
            # Get neighbors within distance threshold
            distances, neighbor_indices = nbrs.kneighbors([positions[i]])
            
            for j, dist in zip(neighbor_indices[0], distances[0]):
                if i != j and dist <= self.max_connection_distance:
                    # Calculate edge features
                    edge_feat = self._calculate_edge_features(
                        positions[i], positions[j], 
                        neuron_data[indices[i]], neuron_data[indices[j]],
                        dist
                    )
                    
                    # Simulate connectivity labels (in real data, this would come from connectome)
                    # For demonstration, use distance-based probability
                    connection_prob = np.exp(-dist / 100.0)  # Closer neurons more likely connected
                    label = 1 if np.random.rand() < connection_prob else 0
                    
                    edges.append([i, j])
                    edge_features.append(edge_feat)
                    edge_labels.append(label)
        
        if not edges:
            return np.array([]).reshape(0, 2), np.array([]).reshape(0, 8), np.array([])
        
        return np.array(edges), np.array(edge_features), np.array(edge_labels)
    
    def _calculate_edge_features(
        self,
        pos1: np.ndarray,
        pos2: np.ndarray, 
        neuron1: Dict,
        neuron2: Dict,
        distance: float
    ) -> np.ndarray:
        """Calculate edge features between two neurons"""
        features = []
        
        # Spatial features
        features.append(distance)  # Euclidean distance
        
        # Direction vector (normalized)
        direction = pos2 - pos1
        direction = direction / (np.linalg.norm(direction) + 1e-8)
        features.extend(direction)  # 3 components
        
        # Morphological compatibility features
        morph1 = neuron1['features']
        morph2 = neuron2['features']
        
        # Size ratio
        size1 = morph1.get('total_length', 0) + morph1.get('total_surface_area', 0)
        size2 = morph2.get('total_length', 0) + morph2.get('total_surface_area', 0)
        size_ratio = (size1 + 1e-8) / (size2 + 1e-8)
        features.append(np.log(size_ratio))
        
        # Branch complexity difference
        branch1 = morph1.get('num_bifurcations', 0) + morph1.get('num_terminations', 0)
        branch2 = morph2.get('num_bifurcations', 0) + morph2.get('num_terminations', 0)
        branch_diff = abs(branch1 - branch2) / (branch1 + branch2 + 1e-8)
        features.append(branch_diff)
        
        # Axon-dendrite compatibility (simplified)
        axon1 = morph1.get('num_axon', 0)
        dendrite1 = morph1.get('num_dendrite', 0) + morph1.get('num_apical', 0)
        axon2 = morph2.get('num_axon', 0) 
        dendrite2 = morph2.get('num_dendrite', 0) + morph2.get('num_apical', 0)
        
        # Potential for synaptic contact (axon of one with dendrite of other)
        synapse_potential = (axon1 * dendrite2 + axon2 * dendrite1) / (
            (axon1 + axon2 + dendrite1 + dendrite2) + 1e-8
        )
        features.append(synapse_potential)
        
        # Radius compatibility
        radius1 = morph1.get('avg_radius', 1.0)
        radius2 = morph2.get('avg_radius', 1.0) 
        radius_ratio = min(radius1, radius2) / (max(radius1, radius2) + 1e-8)
        features.append(radius_ratio)
        
        return np.array(features, dtype=np.float32)
    
    def len(self) -> int:
        return len(self.data_list)
    
    def get(self, idx: int) -> Data:
        return self.data_list[idx]
```
