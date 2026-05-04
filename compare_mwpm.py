"""
compare_mwpm.py
===============

Compare the GNN decoder against MWPM (Minimum Weight Perfect Matching).

MWPM is the standard fast decoder for surface codes. It uses information
about the noise model to weight edges in a graph, then finds the minimum
weight matching to identify errors.

We use PyMatching - a fast, optimized implementation.
"""

import numpy as np
import time
import pymatching
import stim

from data_generator import (
    create_surface_code_circuit,
    generate_samples,
)


def create_mwpm_decoder(circuit):
    """
    Create a PyMatching decoder from a Stim circuit.
    
    PyMatching automatically extracts the detector error model and builds
    the matching graph with optimal edge weights.
    
    Args:
        circuit: A Stim circuit
    
    Returns:
        A PyMatching decoder
    """
    
    # Get the detector error model from the circuit
    # This contains all the information about how errors map to detectors
    detector_error_model = circuit.detector_error_model(decompose_errors=True)
    
    # Create the matching decoder
    matcher = pymatching.Matching.from_detector_error_model(detector_error_model)
    
    return matcher


def evaluate_mwpm(distance, rounds, error_rate, num_samples=10000):
    """
    Evaluate MWPM decoder performance.
    
    Args:
        distance: Code distance
        rounds: Number of stabilizer measurement rounds
        error_rate: Physical error rate
        num_samples: How many samples to test
    
    Returns:
        failure_rate: Fraction of samples MWPM decoded incorrectly
    """
    
    # Build the circuit
    circuit = create_surface_code_circuit(distance, rounds, error_rate)
    
    # Create the matching decoder (knows the noise model)
    matcher = create_mwpm_decoder(circuit)
    
    # Generate test data
    detections, true_flips = generate_samples(circuit, num_samples)
    
    # Decode each sample with MWPM
    failures = 0
    
    for i in range(num_samples):
        # Get detector events for this sample
        sample_detections = detections[i]
        true_label = true_flips[i]
        
        # MWPM predicts whether logical qubit flipped
        predicted_flip = matcher.decode(sample_detections)
        
        # Convert to integer
        predicted = int(predicted_flip[0]) if hasattr(predicted_flip, '__len__') else int(predicted_flip)
        
        # Count failures
        if predicted != true_label:
            failures += 1
    
    failure_rate = failures / num_samples
    return failure_rate


def measure_mwpm_speed(distance, rounds, error_rate=0.001, num_samples=1000):
    """
    Measure MWPM decoding speed.
    
    Args:
        distance: Code distance
        rounds: Number of measurement rounds
        error_rate: Physical error rate
        num_samples: Number of samples to time
    
    Returns:
        average_time_per_sample: in seconds
    """
    
    # Setup
    circuit = create_surface_code_circuit(distance, rounds, error_rate)
    matcher = create_mwpm_decoder(circuit)
    detections, _ = generate_samples(circuit, num_samples)
    
    # Time the decoding
    start_time = time.time()
    
    for i in range(num_samples):
        _ = matcher.decode(detections[i])
    
    total_time = time.time() - start_time
    avg_time = total_time / num_samples
    
    return avg_time


def compare_decoders(model, distance, rounds, error_rates=None, num_samples=10000,
                     device='cpu'):
    """
    Compare GNN and MWPM decoders side by side.
    
    Args:
        model: Trained GNN model
        distance: Code distance
        rounds: Number of rounds
        error_rates: List of error rates to test
        num_samples: Samples per error rate
        device: 'cuda' or 'cpu'
    
    Returns:
        Dict with 'gnn' and 'mwpm' results
    """
    
    from evaluate import measure_failure_rate
    
    if error_rates is None:
        error_rates = [0.001, 0.002, 0.003, 0.004, 0.005]
    
    print(f"\nComparing GNN vs MWPM (d={distance}, rounds={rounds})")
    print("=" * 60)
    print(f"{'Error rate':<12} {'GNN':<15} {'MWPM':<15} {'GNN better?':<10}")
    print("-" * 60)
    
    results = {'error_rates': error_rates, 'gnn': [], 'mwpm': []}
    
    for p in error_rates:
        # GNN performance
        gnn_failure = measure_failure_rate(
            model, distance, rounds, p, num_samples, device=device
        )
        
        # MWPM performance
        mwpm_failure = evaluate_mwpm(distance, rounds, p, num_samples)
        
        results['gnn'].append(gnn_failure)
        results['mwpm'].append(mwpm_failure)
        
        better = "yes" if gnn_failure < mwpm_failure else "no"
        print(f"{p:<12.4f} {gnn_failure:<15.6f} {mwpm_failure:<15.6f} {better:<10}")
    
    return results


# Run comparison when executed directly
if __name__ == "__main__":
    import torch
    from evaluate import load_model, measure_speed
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load trained model
    model, checkpoint = load_model("gnn_d3.pt", device=device)
    distance = checkpoint['distance']
    rounds = checkpoint['rounds']
    
    # Compare on multiple error rates
    results = compare_decoders(model, distance, rounds, num_samples=2000, device=device)
    
    # Compare speed too
    print("\n" + "=" * 60)
    print("Speed comparison:")
    print("-" * 60)
    
    gnn_time = measure_speed(model, distance, rounds, num_samples=1000, device=device)
    mwpm_time = measure_mwpm_speed(distance, rounds, num_samples=1000)
    
    print(f"GNN:  {gnn_time*1e6:.2f} microseconds per sample")
    print(f"MWPM: {mwpm_time*1e6:.2f} microseconds per sample")
    print(f"GNN is {mwpm_time/gnn_time:.2f}x relative to MWPM")
    
    print("\nDone!")
