"""
evaluate.py
===========

Evaluate the trained GNN decoder.

Computes:
- Logical failure rate at different error rates
- Comparison with MWPM decoder
- Decoding speed measurements
"""

import torch
import numpy as np
import time
from torch_geometric.data import Batch

from data_generator import (
    create_surface_code_circuit,
    generate_samples,
    get_detector_coordinates,
    get_detector_types,
)
from graph_builder import build_graph_batch
from model import GNNDecoder


def load_model(model_path, device='cpu'):
    """
    Load a previously trained model from a file.
    
    Args:
        model_path: Path to the saved model
        device: 'cuda' or 'cpu'
    
    Returns:
        Loaded model in evaluation mode
    """
    
    checkpoint = torch.load(model_path, map_location=device)
    
    model = GNNDecoder(input_dim=5).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Loaded model trained for d={checkpoint['distance']}, "
          f"dt={checkpoint['rounds']}, "
          f"test_acc={checkpoint['test_accuracy']:.4f}")
    
    return model, checkpoint


def measure_failure_rate(model, distance, rounds, error_rate, num_samples=10000,
                         batch_size=256, device='cpu'):
    """
    Measure the logical failure rate at a specific error rate.
    
    The logical failure rate = fraction of times the decoder makes a wrong prediction.
    Lower is better.
    
    Args:
        model: Trained GNN decoder
        distance: Code distance
        rounds: Number of measurement rounds
        error_rate: Physical error rate to test at
        num_samples: How many samples to evaluate
        batch_size: Batch size
        device: 'cuda' or 'cpu'
    
    Returns:
        failure_rate: float in [0, 1]
    """
    
    # Set up the circuit and metadata
    circuit = create_surface_code_circuit(distance, rounds, error_rate)
    coords = get_detector_coordinates(circuit)
    types = get_detector_types(circuit, distance)
    
    # Generate test data
    detections, flips = generate_samples(circuit, num_samples)
    
    # Build graphs
    graphs = build_graph_batch(detections, coords, types, flips)
    
    # Evaluate in batches
    failures = 0
    total = 0
    
    model.eval()
    with torch.no_grad():
        for i in range(0, len(graphs), batch_size):
            batch_graphs = graphs[i:i + batch_size]
            batch = Batch.from_data_list(batch_graphs).to(device)
            
            logits = model(batch)
            preds = (torch.sigmoid(logits) > 0.5).float()
            targets = batch.y.float()
            
            # Count mismatches (decoder errors)
            failures += (preds != targets).sum().item()
            total += targets.size(0)
    
    failure_rate = failures / total
    return failure_rate


def measure_speed(model, distance, rounds, num_samples=1000, batch_size=256,
                  device='cpu'):
    """
    Measure how fast the decoder runs.
    
    Args:
        model: Trained GNN decoder
        distance: Code distance
        rounds: Number of measurement rounds
        num_samples: How many samples to time
        batch_size: Batch size
        device: 'cuda' or 'cpu'
    
    Returns:
        average_time_per_sample: in seconds
    """
    
    # Generate test data
    circuit = create_surface_code_circuit(distance, rounds, 0.001)
    coords = get_detector_coordinates(circuit)
    types = get_detector_types(circuit, distance)
    detections, flips = generate_samples(circuit, num_samples)
    graphs = build_graph_batch(detections, coords, types, flips)
    
    # Warm up (first run is often slow)
    warm_up_batch = Batch.from_data_list(graphs[:batch_size]).to(device)
    model.eval()
    with torch.no_grad():
        for _ in range(3):
            _ = model(warm_up_batch)
    
    # Time the actual decoding
    start_time = time.time()
    
    with torch.no_grad():
        for i in range(0, len(graphs), batch_size):
            batch_graphs = graphs[i:i + batch_size]
            batch = Batch.from_data_list(batch_graphs).to(device)
            _ = model(batch)
    
    end_time = time.time()
    total_time = end_time - start_time
    avg_time = total_time / num_samples
    
    return avg_time


def sweep_error_rates(model, distance, rounds, error_rates=None,
                      num_samples=10000, device='cpu'):
    """
    Test the model at multiple error rates and return failure rates.
    
    Useful for plotting performance curves.
    
    Args:
        model: Trained GNN decoder
        distance: Code distance
        rounds: Number of measurement rounds
        error_rates: List of error rates to test (default: paper's range)
        num_samples: Samples per error rate
        device: 'cuda' or 'cpu'
    
    Returns:
        Dict mapping error_rate -> failure_rate
    """
    
    if error_rates is None:
        error_rates = [0.001, 0.002, 0.003, 0.004, 0.005]
    
    results = {}
    
    print(f"\nMeasuring GNN performance at different error rates")
    print(f"(d={distance}, rounds={rounds}, samples={num_samples})")
    print("-" * 50)
    
    for p in error_rates:
        failure_rate = measure_failure_rate(
            model, distance, rounds, p, num_samples, device=device
        )
        results[p] = failure_rate
        print(f"  p={p:.4f}: failure_rate = {failure_rate:.6f}")
    
    return results


# Run evaluation when executed directly
if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load the trained model
    model, checkpoint = load_model("gnn_d3.pt", device=device)
    
    distance = checkpoint['distance']
    rounds = checkpoint['rounds']
    
    # Test across different error rates
    results = sweep_error_rates(model, distance, rounds, num_samples=5000, device=device)
    
    # Measure speed
    avg_time = measure_speed(model, distance, rounds, num_samples=1000, device=device)
    print(f"\nAverage decoding time: {avg_time*1e6:.2f} microseconds per sample")
    
    print("\nEvaluation complete!")
