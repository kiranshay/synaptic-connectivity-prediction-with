```python
"""
Data loader for NeuroMorpho.org morphological data
"""
import os
import json
import requests
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import logging
from pathlib import Path
import pickle
from tqdm import tqdm

logger = logging.getLogger(__name__)

class NeuroMorphoLoader:
    """Loader for NeuroMorpho.org morphological data"""
    
    def __init__(self, cache_dir: str, api_url: str = "http://neuromorpho.org/api/"):
        self.cache_dir = Path(cache_dir)
        self.api_url = api_url
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
    def search_neurons(
        self,
        brain_region: Optional[str] = None,
        cell_type: Optional[str] = None,
        species: Optional[str] = None,
        limit: int = 1000
    ) -> pd.DataFrame:
        """
        Search for neurons matching criteria
        
        Args:
            brain_region: Brain region filter (e.g., "hippocampus")
            cell_type: Cell type filter (e.g., "pyramidal")
            species: Species filter (e.g., "mouse")
            limit: Maximum number of neurons to return
            
        Returns:
            DataFrame with neuron metadata
        """
        cache_key = f"search_{brain_region}_{cell_type}_{species}_{limit}"
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        
        if cache_file.exists():
            logger.info(f"Loading cached search results from {cache_file}")
            return pd.read_pickle(cache_file)
        
        # Build query parameters
        params = {"size": limit}
        if brain_region:
            params["q"] = f"brain_region:{brain_region}"
        if cell_type:
            cell_query = f"cell_type:{cell_type}"
            params["q"] = params.get("q", "") + f" AND {cell_query}" if "q" in params else cell_query
        if species:
            species_query = f"species:{species}"
            params["q"] = params.get("q", "") + f" AND {species_query}" if "q" in params else species_query
        
        logger.info(f"Searching NeuroMorpho.org with query: {params}")
        
        try:
            response = requests.get(f"{self.api_url}neuron/select", params=params)
            response.raise_for_status()
            
            data = response.json()
            neurons_df = pd.DataFrame(data["_embedded"]["neuronResources"])
            
            # Cache results
            neurons_df.to_pickle(cache_file)
            logger.info(f"Found {len(neurons_df)} neurons, cached to {cache_file}")
            
            return neurons_df
            
        except Exception as e:
            logger.error(f"Error searching NeuroMorpho.org: {e}")
            return pd.DataFrame()
    
    def download_morphology(self, neuron_name: str) -> Optional[str]:
        """
        Download SWC file for a neuron
        
        Args:
            neuron_name: Name of the neuron
            
        Returns:
            Path to downloaded SWC file or None if failed
        """
        swc_file = self.cache_dir / f"{neuron_name}.swc"
        
        if swc_file.exists():
            return str(swc_file)
        
        try:
            # Get download URL
            response = requests.get(f"{self.api_url}neuron/name/{neuron_name}")
            response.raise_for_status()
            
            neuron_data = response.json()
            download_url = neuron_data.get("archive")
            
            if not download_url:
                logger.warning(f"No download URL for neuron {neuron_name}")
                return None
            
            # Download SWC file
            logger.info(f"Downloading {neuron_name} from {download_url}")
            swc_response = requests.get(download_url)
            swc_response.raise_for_status()
            
            # Save to cache
            with open(swc_file, 'w') as f:
                f.write(swc_response.text)
            
            return str(swc_file)
            
        except Exception as e:
            logger.error(f"Error downloading {neuron_name}: {e}")
            return None
    
    def batch_download(self, neurons_df: pd.DataFrame, max_neurons: int = 100) -> List[str]:
        """
        Download multiple morphologies
        
        Args:
            neurons_df: DataFrame with neuron metadata
            max_neurons: Maximum number to download
            
        Returns:
            List of paths to successfully downloaded SWC files
        """
        downloaded_files = []
        
        for idx, row in tqdm(neurons_df.head(max_neurons).iterrows(), 
                           desc="Downloading morphologies",
                           total=min(len(neurons_df), max_neurons)):
            neuron_name = row.get("neuron_name", row.get("name"))
            if neuron_name:
                swc_file = self.download_morphology(neuron_name)
                if swc_file:
                    downloaded_files.append(swc_file)
        
        logger.info(f"Successfully downloaded {len(downloaded_files)} morphologies")
        return downloaded_files

class SWCParser:
    """Parser for SWC (Standardized Wire format Compartment) files"""
    
    def __init__(self):
        # SWC compartment types
        self.compartment_types = {
            0: "undefined",
            1: "soma", 
            2: "axon",
            3: "dendrite",
            4: "apical"
        }
    
    def parse_swc_file(self, swc_path: str) -> pd.DataFrame:
        """
        Parse SWC file into DataFrame
        
        Args:
            swc_path: Path to SWC file
            
        Returns:
            DataFrame with columns: [id, type, x, y, z, radius, parent_id]
        """
        try:
            # Read SWC file, skipping comment lines
            data = []
            with open(swc_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#'):
                        parts = line.split()
                        if len(parts) >= 7:
                            data.append([
                                int(parts[0]),      # id
                                int(parts[1]),      # type
                                float(parts[2]),    # x
                                float(parts[3]),    # y  
                                float(parts[4]),    # z
                                float(parts[5]),    # radius
                                int(parts[6])       # parent_id
                            ])
            
            df = pd.DataFrame(data, columns=['id', 'type', 'x', 'y', 'z', 'radius', 'parent_id'])
            
            # Add compartment type names
            df['compartment'] = df['type'].map(self.compartment_types)
            
            return df
            
        except Exception as e:
            logger.error(f"Error parsing SWC file {swc_path}: {e}")
            return pd.DataFrame()
    
    def extract_morphometrics(self, swc_df: pd.DataFrame) -> Dict[str, float]:
        """
        Extract morphometric features from SWC data
        
        Args:
            swc_df: DataFrame with parsed SWC data
            
        Returns:
            Dictionary of morphometric features
        """
        if swc_df.empty:
            return {}
        
        features = {}
        
        try:
            # Basic statistics
            features['num_compartments'] = len(swc_df)
            features['num_branches'] = len(swc_df[swc_df['parent_id'] != -1])
            
            # Spatial extent
            features['width_x'] = swc_df['x'].max() - swc_df['x'].min()
            features['width_y'] = swc_df['y'].max() - swc_df['y'].min()
            features['width_z'] = swc_df['z'].max() - swc_df['z'].min()
            features['max_distance_from_soma'] = np.sqrt(
                (swc_df['x'] - swc_df.iloc[0]['x'])**2 +
                (swc_df['y'] - swc_df.iloc[0]['y'])**2 +
                (swc_df['z'] - swc_df.iloc[0]['z'])**2
            ).max()
            
            # Compartment type counts
            for comp_type in self.compartment_types.values():
                if comp_type != "undefined":
                    count = len(swc_df[swc_df['compartment'] == comp_type])
                    features[f'num_{comp_type}'] = count
            
            # Branch points and terminations
            parent_counts = swc_df['parent_id'].value_counts()
            features['num_bifurcations'] = len(parent_counts[parent_counts >= 2])
            features['num_terminations'] = len(swc_df) - len(parent_counts)
            
            # Surface area and volume estimates
            if len(swc_df) > 1:
                # Calculate segment lengths and surface areas
                segment_data = []
                for _, row in swc_df.iterrows():
                    if row['parent_id'] != -1:
                        parent_row = swc_df[swc_df['id'] == row['parent_id']]
                        if not parent_row.empty:
                            parent_row = parent_row.iloc[0]
                            length = np.sqrt(
                                (row['x'] - parent_row['x'])**2 +
                                (row['y'] - parent_row['y'])**2 +
                                (row['z'] - parent_row['z'])**2
                            )
                            avg_radius = (row['radius'] + parent_row['radius']) / 2
                            surface_area = 2 * np.pi * avg_radius * length
                            volume = np.pi * avg_radius**2 * length
                            segment_data.append((length, surface_area, volume))
                
                if segment_data:
                    lengths, surface_areas, volumes = zip(*segment_data)
                    features['total_length'] = sum(lengths)
                    features['total_surface_area'] = sum(surface_areas)
                    features['total_volume'] = sum(volumes)
                    features['avg_segment_length'] = np.mean(lengths)
                    features['avg_radius'] = swc_df['radius'].mean()
            
        except Exception as e:
            logger.error(f"Error extracting morphometrics: {e}")
        
        return features
```
