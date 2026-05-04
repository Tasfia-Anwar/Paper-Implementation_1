"""
graph_builder.py
================

Converts raw detector data into graphs for the GNN.

For each experimental run:
1. Find which detectors fired (these become nodes)
2. Annotate each node with: stabilizer type + (x, y, t) coordinates
3. Connect nearby detectors with edges (based on Euclidean distance)
4. Prune edges to keep graph sparse (keep only k nearest neighbors)
"""

import numpy as np
import torch
from torch_geometric.data import Data


def build_graph(detection_events, detector_coords, detector_types, 
                logical_label, max_neighbors=6):
    """
    Build a single graph from one experimental run.
    
    Args:
        detection_events: 1D array, which detectors fired (1) or not (0)
        detector_coords: dict mapping detector index -> (x, y, t)
        detector_types: 1D array, type of each detector (0=Z, 1=X)
        logical_label: 0 or 1, did logical qubit flip
        max_neighbors: Maximum edges per node (graph degree cap)
    
    Returns:
        A torch_geometric Data object representing the graph
    """
    
    # Find indices of detectors that actually fired
    fired_indices = np.where(detection_events == 1)[0]
    num_nodes = len(fired_indices)
    
    # Handle empty graph case (no detectors fired = no error visible)
    if num_nodes == 0:
        # Create a dummy node so the graph is non-empty
        # The model will learn that empty graphs usually mean no logical error
        node_features = torch.zeros((1, 5), dtype=torch.float)
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_weights = torch.zeros((0,), dtype=torch.float)
        return Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_weights,
            y=torch.tensor([logical_label], dtype=torch.float)
        )
    
    # ============================================================
    # STEP 1: Build node features
    # ============================================================
    # Each node has 5 features: (b1, b2, x, y, t)
    # b1, b2 = one-hot encoding of stabilizer type
    # x, y, t = spacetime coordinates
    
    node_features = np.zeros((num_nodes, 5), dtype=np.float32)
    
    for i, det_idx in enumerate(fired_indices):
        x, y, t = detector_coords[det_idx]
        det_type = detector_types[det_idx]
        
        # One-hot encode stabilizer type
        if det_type == 0:  # Z-stabilizer
            node_features[i, 0] = 1.0
            node_features[i, 1] = 0.0
        else:  # X-stabilizer
            node_features[i, 0] = 0.0
            node_features[i, 1] = 1.0
        
        # Add coordinates
        node_features[i, 2] = x
        node_features[i, 3] = y
        node_features[i, 4] = t
    
    # ============================================================
    # STEP 2: Compute edge weights (1 / Euclidean distance)
    # ============================================================
    # For each pair of nodes, compute distance in spacetime
    # Closer nodes = stronger edge weight
    
    # Compute pairwise distances using broadcasting
    coords = node_features[:, 2:5]  # Shape: (num_nodes, 3)
    
    # Squared distances matrix
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    squared_distances = np.sum(diff ** 2, axis=2)
    
    # Avoid divide-by-zero (distance from a node to itself)
    np.fill_diagonal(squared_distances, np.inf)
    
    # Edge weight = 1 / distance
    distances = np.sqrt(squared_distances)
    edge_weights_matrix = 1.0 / (distances + 1e-8)
    np.fill_diagonal(edge_weights_matrix, 0.0)
    
    # ============================================================
    # STEP 3: Prune edges - keep only top-k neighbors per node
    # ============================================================
    # This keeps the graph sparse and computation efficient
    
    edge_list = []
    weight_list = []
    
    for i in range(num_nodes):
        # Get edge weights from node i to all other nodes
        weights_from_i = edge_weights_matrix[i]
        
        # Find top-k strongest edges (largest weights = closest neighbors)
        k = min(max_neighbors, num_nodes - 1)
        if k > 0:
            top_k_indices = np.argsort(weights_from_i)[-k:]
            
            for j in top_k_indices:
                if i != j:
                    edge_list.append([i, j])
                    weight_list.append(weights_from_i[j])
    
    # Convert to torch tensors
    if len(edge_list) > 0:
        edge_index = torch.tensor(edge_list, dtype=torch.long).t()
        edge_weights = torch.tensor(weight_list, dtype=torch.float)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_weights = torch.zeros((0,), dtype=torch.float)
    
    # ============================================================
    # STEP 4: Package everything into a Data object
    # ============================================================
    
    graph = Data(
        x=torch.tensor(node_features, dtype=torch.float),
        edge_index=edge_index,
        edge_attr=edge_weights,
        y=torch.tensor([logical_label], dtype=torch.float)
    )
    
    return graph


def build_graph_batch(detection_events_batch, detector_coords, detector_types,
                      logical_labels, max_neighbors=6):
    """
    Build many graphs at once (one per experimental run).
    
    Args:
        detection_events_batch: 2D array (num_samples, num_detectors)
        detector_coords: dict mapping detector index -> (x, y, t)
        detector_types: 1D array of detector types
        logical_labels: 1D array of logical labels
        max_neighbors: Max edges per node
    
    Returns:
        List of graph Data objects
    """
    
    graphs = []
    num_samples = detection_events_batch.shape[0]
    
    for i in range(num_samples):
        graph = build_graph(
            detection_events=detection_events_batch[i],
            detector_coords=detector_coords,
            detector_types=detector_types,
            logical_label=int(logical_labels[i]),
            max_neighbors=max_neighbors,
        )
        graphs.append(graph)
    
    return graphs


# Quick test when run directly
if __name__ == "__main__":
    from data_generator import (
        create_surface_code_circuit, 
        generate_samples, 
        get_detector_coordinates,
        get_detector_types
    )
    
    print("Testing graph builder...")
    
    # Create circuit and generate data
    circuit = create_surface_code_circuit(distance=3, rounds=3, error_rate=0.005)
    detections, flips = generate_samples(circuit, num_samples=5)
    coords = get_detector_coordinates(circuit)
    types = get_detector_types(circuit, distance=3)
    
    # Build graphs
    graphs = build_graph_batch(detections, coords, types, flips)
    
    print(f"Built {len(graphs)} graphs")
    print(f"First graph: {graphs[0]}")
    print(f"  Nodes: {graphs[0].num_nodes}")
    print(f"  Edges: {graphs[0].num_edges}")
    print(f"  Label: {graphs[0].y.item()}")
    
    print("Graph builder working correctly!")
