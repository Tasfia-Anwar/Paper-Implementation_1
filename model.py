"""
model.py
========

The Graph Neural Network (GNN) decoder architecture.

Architecture (following the paper):
1. Input: graph with 5-dim node features (stabilizer type + x,y,t coordinates)
2. 7 Graph Convolutional layers - nodes exchange messages with neighbors
3. Mean pooling - collapse all node features into one vector
4. 4 Dense (MLP) layers - predict logical error probability
5. Sigmoid output - probability of logical flip (0 to 1)

The paper uses TWO output heads (one for X errors, one for Z errors).
For simplicity, we use ONE head here (predicts logical-Z flip).
You can easily extend it by adding a second head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GraphConv, global_mean_pool


class GNNDecoder(nn.Module):
    """
    Graph Neural Network decoder for quantum error correction.
    
    Takes a syndrome graph as input and predicts whether a logical error occurred.
    """
    
    def __init__(self, input_dim=5, hidden_dims=None):
        """
        Args:
            input_dim: Dimension of node features (5 for surface code)
            hidden_dims: List of hidden layer sizes. If None, use paper's default.
        """
        super().__init__()
        
        # Default architecture from the paper (Table I, left column)
        # for code distance d <= 7
        if hidden_dims is None:
            hidden_dims = [32, 128, 256, 512, 512, 256, 256]
        
        # ============================================================
        # Build 7 graph convolutional layers
        # ============================================================
        # Each layer transforms node features:
        # X'_i = sigma(W1 * X_i + W2 * sum_j(e_ij * X_j) + b)
        # 
        # GraphConv from PyTorch Geometric implements exactly this equation
        
        self.graph_convs = nn.ModuleList()
        
        # First layer: input_dim -> hidden_dims[0]
        self.graph_convs.append(GraphConv(input_dim, hidden_dims[0]))
        
        # Subsequent layers
        for i in range(len(hidden_dims) - 1):
            self.graph_convs.append(GraphConv(hidden_dims[i], hidden_dims[i + 1]))
        
        # ============================================================
        # Build the dense (MLP) classifier head
        # ============================================================
        # After mean pooling, we get a fixed-size vector
        # The MLP processes it down to a single probability
        
        final_dim = hidden_dims[-1]  # Should be 256
        
        self.dense_layers = nn.ModuleList([
            nn.Linear(final_dim, 256),
            nn.Linear(256, 128),
            nn.Linear(128, 64),
            nn.Linear(64, 1),  # Final output: 1 number
        ])
    
    def forward(self, data):
        """
        Forward pass through the network.
        
        Args:
            data: A torch_geometric Data object (or Batch object)
                  containing the graph(s)
        
        Returns:
            logits: Predicted log-odds of logical flip
                    Apply sigmoid to get probability
        """
        
        # Extract graph components
        x = data.x                      # Node features [num_nodes, 5]
        edge_index = data.edge_index    # Edges [2, num_edges]
        edge_weight = data.edge_attr    # Edge weights [num_edges]
        batch = data.batch              # Batch assignment [num_nodes]
        
        # ============================================================
        # STEP 1: Pass through graph convolutional layers
        # ============================================================
        # Each layer: nodes share messages with neighbors and update features
        # ReLU activation after each layer adds nonlinearity
        
        for conv_layer in self.graph_convs:
            x = conv_layer(x, edge_index, edge_weight)
            x = F.relu(x)  # Apply ReLU activation
        
        # ============================================================
        # STEP 2: Mean pooling
        # ============================================================
        # Average all node features within each graph
        # This collapses variable-size graphs into fixed-size vectors
        
        graph_embedding = global_mean_pool(x, batch)
        # Shape: [batch_size, final_hidden_dim]
        
        # ============================================================
        # STEP 3: Pass through dense layers
        # ============================================================
        # ReLU between hidden layers, no activation on the final layer
        # (we'll use BCEWithLogitsLoss which applies sigmoid internally)
        
        out = graph_embedding
        for i, dense in enumerate(self.dense_layers):
            out = dense(out)
            # Apply ReLU on all but the last layer
            if i < len(self.dense_layers) - 1:
                out = F.relu(out)
        
        # Output shape: [batch_size, 1]
        # Squeeze to [batch_size]
        return out.squeeze(-1)
    
    def predict_proba(self, data):
        """
        Get probability predictions (apply sigmoid to logits).
        
        Args:
            data: graph Data object
        
        Returns:
            probabilities in range [0, 1]
        """
        with torch.no_grad():
            logits = self.forward(data)
            return torch.sigmoid(logits)
    
    def predict(self, data, threshold=0.5):
        """
        Get binary predictions (0 or 1).
        
        Args:
            data: graph Data object
            threshold: Decision threshold (default 0.5)
        
        Returns:
            binary predictions
        """
        probs = self.predict_proba(data)
        return (probs > threshold).long()


# Quick test when run directly
if __name__ == "__main__":
    from data_generator import (
        create_surface_code_circuit, 
        generate_samples, 
        get_detector_coordinates,
        get_detector_types
    )
    from graph_builder import build_graph_batch
    from torch_geometric.data import Batch
    
    print("Testing GNN model...")
    
    # Generate some data
    circuit = create_surface_code_circuit(distance=3, rounds=3, error_rate=0.005)
    detections, flips = generate_samples(circuit, num_samples=8)
    coords = get_detector_coordinates(circuit)
    types = get_detector_types(circuit, distance=3)
    graphs = build_graph_batch(detections, coords, types, flips)
    
    # Combine into a batch
    batch = Batch.from_data_list(graphs)
    
    # Create model
    model = GNNDecoder(input_dim=5)
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {num_params:,}")
    
    # Forward pass
    logits = model(batch)
    probs = torch.sigmoid(logits)
    
    print(f"Output logits shape: {logits.shape}")
    print(f"Predicted probabilities: {probs}")
    print(f"True labels: {batch.y}")
    
    print("Model working correctly!")
