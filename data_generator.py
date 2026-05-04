"""
data_generator.py
=================

Generates training data for the GNN decoder using the Stim simulator.

Stim simulates a surface code memory experiment:
1. Initialize qubits
2. Run several rounds of stabilizer measurements
3. Final measurement of all data qubits
4. Output: list of detector events + logical label (did logical qubit flip?)

We use this data to train the GNN.
"""

import stim
import numpy as np


def create_surface_code_circuit(distance, rounds, error_rate):
    """
    Build a Stim circuit for the rotated surface code memory experiment.
    
    Args:
        distance: Code distance d (size of the d x d grid of data qubits)
        rounds: Number of stabilizer measurement rounds (d_t)
        error_rate: Physical error rate p (e.g., 0.001 = 0.1% error per operation)
    
    Returns:
        A stim.Circuit object representing the full experiment
    """
    
    # Stim has a built-in generator for surface code circuits
    # 'surface_code:rotated_memory_z' = rotated surface code, memory-Z experiment
    # This creates the circuit with all the gates, measurements, and noise
    circuit = stim.Circuit.generated(
        code_task="surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        # Apply circuit-level depolarizing noise to all operations:
        after_clifford_depolarization=error_rate,    # Noise after gates
        after_reset_flip_probability=error_rate,     # Noise after reset
        before_measure_flip_probability=error_rate,  # Noise before measurement
        before_round_data_depolarization=error_rate, # Noise before each round
    )
    
    return circuit


def generate_samples(circuit, num_samples):
    """
    Run the circuit many times and collect detector events + logical labels.
    
    Args:
        circuit: A Stim circuit
        num_samples: How many experiment runs to simulate
    
    Returns:
        detection_events: array of shape (num_samples, num_detectors)
                         Each row is which detectors fired in that run (1=fired, 0=didn't)
        logical_flips: array of shape (num_samples,)
                       Did the logical qubit flip? (1=yes, 0=no)
    """
    
    # Compile the circuit into a fast sampler
    sampler = circuit.compile_detector_sampler()
    
    # Run the experiment num_samples times
    # Returns:
    #   - detection_events: which detectors fired
    #   - observable_flips: did the logical observable flip
    detection_events, observable_flips = sampler.sample(
        shots=num_samples,
        separate_observables=True,
    )
    
    # Convert to integer arrays (Stim returns booleans)
    detection_events = detection_events.astype(np.int8)
    logical_flips = observable_flips.astype(np.int8).flatten()
    
    return detection_events, logical_flips


def get_detector_coordinates(circuit):
    """
    Get the (x, y, t) coordinates of each detector in the circuit.
    
    These coordinates tell us:
    - Where in the qubit grid the detector is (x, y)
    - When in time it fires (t = which round)
    - What type of stabilizer it represents (X-type or Z-type)
    
    Args:
        circuit: A Stim circuit
    
    Returns:
        coords: dict mapping detector index -> (x, y, t)
                where x, y are spatial coords and t is the time/round
    """
    
    # Stim stores coordinates for each detector
    coords_dict = circuit.get_detector_coordinates()
    
    # coords_dict[i] = [x, y, t] for detector i
    # Convert to a regular dict with tuples
    coords = {}
    for detector_idx, coord_list in coords_dict.items():
        if len(coord_list) >= 3:
            coords[detector_idx] = (coord_list[0], coord_list[1], coord_list[2])
        else:
            # Fallback if coordinates are missing
            coords[detector_idx] = (0.0, 0.0, 0.0)
    
    return coords


def get_detector_types(circuit, distance):
    """
    Determine which detectors are X-type vs Z-type stabilizers.
    
    In the rotated surface code:
    - Z-stabilizers detect bit-flip (X) errors
    - X-stabilizers detect phase-flip (Z) errors
    
    For a memory-Z experiment, both types appear, and we need to distinguish them.
    
    Args:
        circuit: A Stim circuit
        distance: Code distance
    
    Returns:
        types: array where types[i] = 0 if Z-detector, 1 if X-detector
    """
    
    coords = get_detector_coordinates(circuit)
    num_detectors = circuit.num_detectors
    
    # In Stim's surface code convention:
    # - Z-stabilizers are at positions where (x + y) is one parity
    # - X-stabilizers are at positions where (x + y) is the other parity
    # We use a simple rule based on coordinate parity
    
    types = np.zeros(num_detectors, dtype=np.int8)
    for i in range(num_detectors):
        x, y, t = coords[i]
        # Even sum = Z-stabilizer, odd sum = X-stabilizer
        # (This is the convention; may need flipping based on your setup)
        if int(x + y) % 2 == 0:
            types[i] = 0  # Z-type
        else:
            types[i] = 1  # X-type
    
    return types


# Quick test when run directly
if __name__ == "__main__":
    print("Testing data generator...")
    
    # Create a small surface code circuit (distance 3, 3 rounds)
    circuit = create_surface_code_circuit(distance=3, rounds=3, error_rate=0.001)
    print(f"Number of detectors: {circuit.num_detectors}")
    
    # Generate 10 samples
    detections, flips = generate_samples(circuit, num_samples=10)
    print(f"Detection events shape: {detections.shape}")
    print(f"Logical flip rate: {flips.mean():.3f}")
    
    # Check coordinates
    coords = get_detector_coordinates(circuit)
    print(f"First detector coordinates: {coords[0]}")
    
    print("Data generator working correctly!")
