"""
train.py
========

Training loop for the GNN decoder.

Following the paper's approach:
1. Generate fresh data each batch (no overfitting since data isn't reused)
2. Use Adam optimizer with learning rate 1e-4
3. Train across multiple error rates [0.001, 0.002, 0.003, 0.004, 0.005]
4. Use binary cross-entropy loss
5. Decay learning rate when accuracy plateaus
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.data import Batch
import numpy as np
from tqdm import tqdm
import os

from data_generator import (
    create_surface_code_circuit,
    generate_samples,
    get_detector_coordinates,
    get_detector_types,
)
from graph_builder import build_graph_batch
from model import GNNDecoder


def train_one_batch(model, optimizer, loss_fn, batch, device):
    """
    Train the model on a single batch of graphs.
    
    Args:
        model: The GNN model
        optimizer: Adam optimizer
        loss_fn: Binary cross-entropy loss
        batch: A batched graph object
        device: 'cuda' or 'cpu'
    
    Returns:
        loss value (float), accuracy (float)
    """
    
    # Move data to device (GPU if available)
    batch = batch.to(device)
    
    # Set model to training mode (enables dropout if any, etc.)
    model.train()
    
    # Zero out gradients from previous batch
    optimizer.zero_grad()
    
    # Forward pass: compute predictions
    logits = model(batch)
    
    # Compute loss against true labels
    targets = batch.y.float()
    loss = loss_fn(logits, targets)
    
    # Backward pass: compute gradients
    loss.backward()
    
    # Update weights
    optimizer.step()
    
    # Compute accuracy for monitoring
    with torch.no_grad():
        preds = (torch.sigmoid(logits) > 0.5).float()
        accuracy = (preds == targets).float().mean().item()
    
    return loss.item(), accuracy


def evaluate(model, test_graphs, device, batch_size=256):
    """
    Evaluate the model on a test set.
    
    Args:
        model: The GNN model
        test_graphs: List of graphs to test on
        device: 'cuda' or 'cpu'
        batch_size: Batch size for evaluation
    
    Returns:
        accuracy on the test set, logical failure rate
    """
    
    model.eval()
    
    correct = 0
    total = 0
    failures = 0
    
    with torch.no_grad():
        # Process in batches
        for i in range(0, len(test_graphs), batch_size):
            batch_graphs = test_graphs[i:i + batch_size]
            batch = Batch.from_data_list(batch_graphs).to(device)
            
            # Get predictions
            logits = model(batch)
            preds = (torch.sigmoid(logits) > 0.5).float()
            targets = batch.y.float()
            
            # Count correct predictions
            correct += (preds == targets).sum().item()
            total += targets.size(0)
            
            # Count logical failures (places where decoder was wrong)
            # If we predict no flip but there was one, OR
            # we predict flip but there wasn't one -> logical failure
            failures += (preds != targets).sum().item()
    
    accuracy = correct / total
    failure_rate = failures / total
    
    return accuracy, failure_rate


def train(distance=3, rounds=3, num_epochs=100, samples_per_epoch=10000,
          batch_size=256, learning_rate=1e-4, save_path="gnn_model.pt"):
    """
    Main training function.
    
    Args:
        distance: Code distance (3, 5, 7, or 9)
        rounds: Number of stabilizer measurement rounds
        num_epochs: How many epochs to train for
        samples_per_epoch: How much fresh data per epoch
        batch_size: Batch size
        learning_rate: Initial learning rate
        save_path: Where to save the trained model
    
    Returns:
        Trained model + training history
    """
    
    # Set device (use GPU if available)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # ============================================================
    # SETUP: Create model, optimizer, loss
    # ============================================================
    
    model = GNNDecoder(input_dim=5).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # BCEWithLogitsLoss = Sigmoid + Binary Cross-Entropy combined
    # More numerically stable than computing them separately
    loss_fn = nn.BCEWithLogitsLoss()
    
    # ============================================================
    # SETUP: Pre-create circuits for each error rate
    # ============================================================
    # The paper trains across multiple error rates for robustness
    
    error_rates = [0.001, 0.002, 0.003, 0.004, 0.005]
    circuits = {}
    coords_dict = {}
    types_dict = {}
    
    for p in error_rates:
        circuit = create_surface_code_circuit(distance, rounds, p)
        circuits[p] = circuit
        coords_dict[p] = get_detector_coordinates(circuit)
        types_dict[p] = get_detector_types(circuit, distance)
    
    # ============================================================
    # SETUP: Pre-generate a fixed test set for evaluation
    # ============================================================
    # Test at p = 0.001 (the realistic operating regime)
    
    print("Generating test set...")
    test_circuit = circuits[0.001]
    test_detections, test_flips = generate_samples(test_circuit, num_samples=5000)
    test_graphs = build_graph_batch(
        test_detections, 
        coords_dict[0.001], 
        types_dict[0.001], 
        test_flips,
    )
    
    # ============================================================
    # TRAINING LOOP
    # ============================================================
    
    history = {
        'train_loss': [],
        'train_accuracy': [],
        'test_accuracy': [],
        'test_failure_rate': [],
    }
    
    best_test_accuracy = 0
    
    print(f"\nStarting training for d={distance}, dt={rounds}")
    print(f"Epochs: {num_epochs}, Samples per epoch: {samples_per_epoch}")
    print("=" * 60)
    
    for epoch in range(num_epochs):
        epoch_losses = []
        epoch_accuracies = []
        
        # ----------------------------------------
        # Generate fresh training data for this epoch
        # ----------------------------------------
        # Pick random error rates so the network learns to handle all of them
        
        num_batches = samples_per_epoch // batch_size
        
        progress_bar = tqdm(range(num_batches), desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for batch_idx in progress_bar:
            # Pick a random error rate for this batch
            p = np.random.choice(error_rates)
            
            # Generate fresh samples
            detections, flips = generate_samples(circuits[p], batch_size)
            
            # Build graphs
            graphs = build_graph_batch(
                detections,
                coords_dict[p],
                types_dict[p],
                flips,
            )
            
            # Combine into a batch object
            batch = Batch.from_data_list(graphs)
            
            # Train one step
            loss, accuracy = train_one_batch(
                model, optimizer, loss_fn, batch, device
            )
            
            epoch_losses.append(loss)
            epoch_accuracies.append(accuracy)
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{loss:.4f}",
                'acc': f"{accuracy:.4f}"
            })
        
        # ----------------------------------------
        # End of epoch: evaluate on test set
        # ----------------------------------------
        
        avg_loss = np.mean(epoch_losses)
        avg_train_acc = np.mean(epoch_accuracies)
        test_acc, test_failure = evaluate(model, test_graphs, device)
        
        history['train_loss'].append(avg_loss)
        history['train_accuracy'].append(avg_train_acc)
        history['test_accuracy'].append(test_acc)
        history['test_failure_rate'].append(test_failure)
        
        print(f"Epoch {epoch+1}: train_loss={avg_loss:.4f}, "
              f"train_acc={avg_train_acc:.4f}, "
              f"test_acc={test_acc:.4f}, "
              f"failure_rate={test_failure:.4f}")
        
        # Save best model
        if test_acc > best_test_accuracy:
            best_test_accuracy = test_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'distance': distance,
                'rounds': rounds,
                'epoch': epoch,
                'test_accuracy': test_acc,
            }, save_path)
            print(f"  -> Saved best model (acc={test_acc:.4f})")
        
        # ----------------------------------------
        # Manual learning rate decay
        # ----------------------------------------
        # Halve learning rate every 30 epochs (rough version of what paper does)
        if (epoch + 1) % 30 == 0:
            for param_group in optimizer.param_groups:
                param_group['lr'] *= 0.5
            print(f"  -> Reduced learning rate to {param_group['lr']}")
    
    print("=" * 60)
    print(f"Training complete. Best test accuracy: {best_test_accuracy:.4f}")
    
    return model, history


# Run training when executed directly
if __name__ == "__main__":
    # Train a small model first as a quick test
    # For full paper reproduction, increase num_epochs and samples_per_epoch
    
    model, history = train(
        distance=3,
        rounds=3,
        num_epochs=20,           # Paper uses 1000+
        samples_per_epoch=5000,  # Paper uses 10^7
        batch_size=128,
        learning_rate=1e-4,
        save_path="gnn_d3.pt",
    )
    
    print("\nFinal training history:")
    print(f"  Final train accuracy: {history['train_accuracy'][-1]:.4f}")
    print(f"  Final test accuracy:  {history['test_accuracy'][-1]:.4f}")
    print(f"  Final failure rate:   {history['test_failure_rate'][-1]:.4f}")
