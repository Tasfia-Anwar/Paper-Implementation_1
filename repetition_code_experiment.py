"""
repetition_code_experiment.py
==============================

Train the GNN on Google's experimental repetition code data.

The repetition code is a 1D chain of qubits with Z-Z stabilizers between neighbors.
It only protects against bit-flip errors, but it's simpler than the surface code
and Google released real experimental data we can use.

Google's dataset:
- d=25 repetition code over 50 rounds
- ~10^6 samples  
- Available at: https://doi.org/10.5281/zenodo.6804040

We can extract smaller code distances by taking subsets of qubits.

NOTE: To run this, you need to download the actual experimental data.
This script shows the structure - replace generate_repetition_code_simulated()
with code that loads Google's data.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Data, Batch
from tqdm import tqdm

import stim

from model import GNNDecoder


def create_repetition_code_circuit(distance, rounds, error_rate):
    """
    Create a Stim circuit for the bit-flip repetition code.
    
    Args:
        distance: Code distance (number of data qubits)
        rounds: Number of stabilizer measurement rounds
        error_rate: Physical error rate
    
    Returns:
        A Stim circuit
    """
    
    # Stim has a built-in repetition code generator
    circuit = stim.Circuit.generated(
        code_task="repetition_code:memory",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=error_rate,
        after_reset_flip_probability=error_rate,
        before_measure_flip_probability=error_rate,
        before_round_data_depolarization=error_rate,
    )
    
    return circuit


def generate_repetition_code_simulated(distance, rounds, num_samples, error_rate):
    """
    Generate simulated repetition code data.
    
    REPLACE THIS with code that loads Google's actual experimental data
    if you want to follow the paper exactly.
    
    Args:
        distance: Code distance
        rounds: Number of measurement rounds
        num_samples: Number of samples to generate
        error_rate: Physical error rate (only used for simulation)
    
    Returns:
        detection_events: 2D array of detector events
        logical_flips: 1D array of logical labels
        circuit: The Stim circuit (used to extract coordinates)
    """
    
    circuit = create_repetition_code_circuit(distance, rounds, error_rate)
    sampler = circuit.compile_detector_sampler()
    
    detections, observables = sampler.sample(
        shots=num_samples, 
        separate_observables=True,
    )
    
    return (
        detections.astype(np.int8),
        observables.astype(np.int8).flatten(),
        circuit,
    )


def load_google_data(filepath, distance):
    """
    Load Google's experimental repetition code data.
    
    NOTE: This is a placeholder. You need to:
    1. Download the data from Google's Zenodo link
    2. Process it to match the format
    
    The data should provide:
    - detection_events: which detectors fired
    - logical flips: did logical qubit flip
    
    Args:
        filepath: Path to Google's data file
        distance: Code distance to extract
    
    Returns:
        detections, flips, coords
    """
    
    raise NotImplementedError(
        "Download Google's experimental data from "
        "https://doi.org/10.5281/zenodo.6804040 "
        "and implement loading logic here."
    )


def build_repetition_code_graph(detection_events, num_detectors, rounds,
                                 distance, logical_label, max_neighbors=4):
    """
    Build a graph for the repetition code (simpler than surface code).
    
    For the repetition code:
    - Detectors are along a 1D line
    - Coordinates are (x, t) - position and time
    - Only one type of stabilizer (no need for type encoding)
    
    Args:
        detection_events: 1D array of detector events
        num_detectors: Total number of detectors
        rounds: Number of rounds
        distance: Code distance
        logical_label: 0 or 1
        max_neighbors: Max edges per node
    
    Returns:
        A torch_geometric Data object
    """
    
    # Get detectors that fired
    fired = np.where(detection_events == 1)[0]
    num_nodes = len(fired)
    
    # Handle empty case
    if num_nodes == 0:
        return Data(
            x=torch.zeros((1, 2), dtype=torch.float),
            edge_index=torch.zeros((2, 0), dtype=torch.long),
            edge_attr=torch.zeros((0,), dtype=torch.float),
            y=torch.tensor([logical_label], dtype=torch.float),
        )
    
    # Compute coordinates (x, t) for each detector
    # In the repetition code: detector i in round t has spatial position i % (d-1)
    num_stabs_per_round = distance - 1  # d-1 stabilizers in d-qubit rep code
    
    node_features = np.zeros((num_nodes, 2), dtype=np.float32)
    for i, det_idx in enumerate(fired):
        # Spatial position
        x = det_idx % num_stabs_per_round
        # Time round
        t = det_idx // num_stabs_per_round
        node_features[i, 0] = x
        node_features[i, 1] = t
    
    # Compute edge weights based on distance
    coords = node_features
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    squared_dist = np.sum(diff ** 2, axis=2)
    np.fill_diagonal(squared_dist, np.inf)
    weights_matrix = 1.0 / (np.sqrt(squared_dist) + 1e-8)
    np.fill_diagonal(weights_matrix, 0.0)
    
    # Keep only top-k neighbors
    edge_list = []
    weight_list = []
    for i in range(num_nodes):
        k = min(max_neighbors, num_nodes - 1)
        if k > 0:
            top_k = np.argsort(weights_matrix[i])[-k:]
            for j in top_k:
                if i != j:
                    edge_list.append([i, j])
                    weight_list.append(weights_matrix[i, j])
    
    if len(edge_list) > 0:
        edge_index = torch.tensor(edge_list, dtype=torch.long).t()
        edge_attr = torch.tensor(weight_list, dtype=torch.float)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0,), dtype=torch.float)
    
    return Data(
        x=torch.tensor(node_features, dtype=torch.float),
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor([logical_label], dtype=torch.float),
    )


def train_repetition_code(distance=5, rounds=10, num_epochs=20, error_rate=0.005,
                           samples_per_epoch=5000, batch_size=128):
    """
    Train a GNN decoder on the repetition code.
    
    Uses simulated data by default. To use Google's experimental data,
    modify the data generation step to load from file.
    """
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training repetition code GNN: d={distance}, rounds={rounds}")
    print(f"Using device: {device}")
    
    # Create model with smaller input dim (2 instead of 5 for surface code)
    # Repetition code only has 1D + time, so 2D feature vector
    model = GNNDecoder(input_dim=2).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    
    history = {'loss': [], 'accuracy': []}
    
    for epoch in range(num_epochs):
        epoch_losses = []
        epoch_accs = []
        
        num_batches = samples_per_epoch // batch_size
        progress = tqdm(range(num_batches), desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for _ in progress:
            # Generate fresh data
            detections, flips, circuit = generate_repetition_code_simulated(
                distance, rounds, batch_size, error_rate
            )
            num_dets = circuit.num_detectors
            
            # Build graphs
            graphs = []
            for i in range(batch_size):
                graph = build_repetition_code_graph(
                    detections[i], num_dets, rounds, distance, int(flips[i])
                )
                graphs.append(graph)
            
            batch = Batch.from_data_list(graphs).to(device)
            
            # Train step
            model.train()
            optimizer.zero_grad()
            logits = model(batch)
            loss = loss_fn(logits, batch.y.float())
            loss.backward()
            optimizer.step()
            
            with torch.no_grad():
                preds = (torch.sigmoid(logits) > 0.5).float()
                acc = (preds == batch.y.float()).float().mean().item()
            
            epoch_losses.append(loss.item())
            epoch_accs.append(acc)
            progress.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{acc:.4f}"})
        
        avg_loss = np.mean(epoch_losses)
        avg_acc = np.mean(epoch_accs)
        history['loss'].append(avg_loss)
        history['accuracy'].append(avg_acc)
        
        print(f"Epoch {epoch+1}: loss={avg_loss:.4f}, accuracy={avg_acc:.4f}")
    
    # Save model
    save_path = f"gnn_repetition_d{distance}.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'distance': distance,
        'rounds': rounds,
        'final_accuracy': history['accuracy'][-1],
    }, save_path)
    
    print(f"\nModel saved to {save_path}")
    return model, history


if __name__ == "__main__":
    print("=" * 70)
    print("REPETITION CODE GNN DECODER")
    print("=" * 70)
    
    # Train on simulated data
    # To use Google's experimental data, replace generate_repetition_code_simulated
    # with load_google_data and adapt the training loop
    
    model, history = train_repetition_code(
        distance=5,
        rounds=10,
        num_epochs=10,
        error_rate=0.005,
        samples_per_epoch=3000,
        batch_size=128,
    )
    
    print("\nDone! Final accuracy:", history['accuracy'][-1])
