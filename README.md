# GNN Quantum Error Correction Decoder

A simple, clean implementation of the paper:
**"Data-driven decoding of quantum error correcting codes using graph neural networks"**
by Lange et al. (2025).

## What This Does

Trains a Graph Neural Network (GNN) to decode quantum error correction codes.
Given measurement outcomes from a quantum experiment, the GNN predicts
whether a logical error occurred.

## Project Structure

```
gnn_qec_decoder/
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── data_generator.py      # Generate training data using Stim simulator
├── graph_builder.py       # Convert raw syndromes into graphs
├── model.py               # The GNN architecture
├── train.py               # Training loop
├── evaluate.py            # Test the trained model
├── compare_mwpm.py        # Compare with MWPM decoder
└── main.py                # Run everything from one script
```

## How to Run

### Step 1: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run training
```bash
python main.py
```

This will:
1. Generate simulated surface code data using Stim
2. Convert it into graphs
3. Train the GNN
4. Evaluate against MWPM decoder

## Key Concepts

- **Surface code**: A 2D grid of qubits that protects quantum information
- **Stabilizers**: Special measurements that detect errors without destroying data
- **Detectors**: Stabilizers that changed between rounds (signal of an error)
- **Logical error**: When the encoded qubit actually got corrupted (what we predict)
- **Graph**: Nodes = detectors, Edges = nearby detectors connected together
