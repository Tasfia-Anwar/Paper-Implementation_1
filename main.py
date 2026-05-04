"""
main.py
=======

Main entry point - runs the complete pipeline:
1. Train the GNN decoder
2. Evaluate it
3. Compare against MWPM
4. Plot results

Just run: python main.py
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
import os

from train import train
from evaluate import load_model, sweep_error_rates, measure_speed
from compare_mwpm import compare_decoders, measure_mwpm_speed


def plot_comparison(results, save_path="comparison_plot.png"):
    """
    Make a plot comparing GNN and MWPM failure rates.
    
    Args:
        results: Dict with 'error_rates', 'gnn', 'mwpm' keys
        save_path: Where to save the plot
    """
    
    plt.figure(figsize=(10, 6))
    
    error_rates = results['error_rates']
    
    plt.plot(error_rates, results['gnn'], 'o-', label='GNN (ours)', 
             linewidth=2, markersize=8)
    plt.plot(error_rates, results['mwpm'], 's-', label='MWPM (baseline)', 
             linewidth=2, markersize=8)
    
    plt.xlabel('Physical Error Rate', fontsize=12)
    plt.ylabel('Logical Failure Rate', fontsize=12)
    plt.title('GNN vs MWPM Decoder Performance', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    
    print(f"\nPlot saved to {save_path}")


def plot_training_history(history, save_path="training_history.png"):
    """
    Plot training/test accuracy over epochs.
    
    Args:
        history: Dict with 'train_accuracy', 'test_accuracy', etc.
        save_path: Where to save the plot
    """
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history['train_accuracy']) + 1)
    
    # Plot 1: Loss over epochs
    ax1.plot(epochs, history['train_loss'], 'b-', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Training Loss')
    ax1.set_title('Training Loss Curve')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Accuracy over epochs  
    ax2.plot(epochs, history['train_accuracy'], 'b-', label='Train', linewidth=2)
    ax2.plot(epochs, history['test_accuracy'], 'r--', label='Test', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training Progress')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    
    print(f"Training history saved to {save_path}")


def run_full_pipeline(distance=3, rounds=3, num_epochs=20, 
                      samples_per_epoch=5000, eval_samples=2000):
    """
    Run the complete training and evaluation pipeline.
    
    Args:
        distance: Code distance (use small values like 3 for quick testing)
        rounds: Number of stabilizer measurement rounds
        num_epochs: Training epochs
        samples_per_epoch: Training samples per epoch
        eval_samples: How many samples to use for evaluation
    """
    
    print("=" * 70)
    print("GNN QUANTUM ERROR CORRECTION DECODER - FULL PIPELINE")
    print("=" * 70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    print(f"Code distance: {distance}")
    print(f"Rounds: {rounds}")
    print()
    
    model_path = f"gnn_d{distance}_dt{rounds}.pt"
    
    # ============================================================
    # STEP 1: Training
    # ============================================================
    print("\n" + "=" * 70)
    print("STEP 1: TRAINING THE GNN")
    print("=" * 70)
    
    model, history = train(
        distance=distance,
        rounds=rounds,
        num_epochs=num_epochs,
        samples_per_epoch=samples_per_epoch,
        batch_size=128,
        learning_rate=1e-4,
        save_path=model_path,
    )
    
    # Plot training curves
    plot_training_history(history, save_path=f"history_d{distance}.png")
    
    # ============================================================
    # STEP 2: Evaluate at different error rates
    # ============================================================
    print("\n" + "=" * 70)
    print("STEP 2: EVALUATING THE GNN")
    print("=" * 70)
    
    # Reload best model
    model, checkpoint = load_model(model_path, device=device)
    
    # Test at multiple error rates
    gnn_results = sweep_error_rates(
        model, distance, rounds, 
        num_samples=eval_samples, 
        device=device,
    )
    
    # ============================================================
    # STEP 3: Compare against MWPM
    # ============================================================
    print("\n" + "=" * 70)
    print("STEP 3: COMPARING AGAINST MWPM")
    print("=" * 70)
    
    comparison = compare_decoders(
        model, distance, rounds, 
        num_samples=eval_samples,
        device=device,
    )
    
    # Plot comparison
    plot_comparison(comparison, save_path=f"comparison_d{distance}.png")
    
    # ============================================================
    # STEP 4: Speed comparison
    # ============================================================
    print("\n" + "=" * 70)
    print("STEP 4: SPEED COMPARISON")
    print("=" * 70)
    
    gnn_time = measure_speed(model, distance, rounds, num_samples=1000, device=device)
    mwpm_time = measure_mwpm_speed(distance, rounds, num_samples=1000)
    
    print(f"\nGNN decoding time:  {gnn_time*1e6:.2f} microseconds per sample")
    print(f"MWPM decoding time: {mwpm_time*1e6:.2f} microseconds per sample")
    
    if gnn_time < mwpm_time:
        print(f"GNN is {mwpm_time/gnn_time:.2f}x FASTER than MWPM")
    else:
        print(f"GNN is {gnn_time/mwpm_time:.2f}x slower than MWPM")
    
    # ============================================================
    # SUMMARY
    # ============================================================
    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE!")
    print("=" * 70)
    print(f"Model saved to:      {model_path}")
    print(f"Training plot:       history_d{distance}.png")
    print(f"Comparison plot:     comparison_d{distance}.png")
    print()
    print("Final performance summary:")
    print(f"  GNN test accuracy:        {history['test_accuracy'][-1]:.4f}")
    print(f"  GNN failure rate (p=1e-3): {gnn_results[0.001]:.6f}")
    
    return model, history, comparison


if __name__ == "__main__":
    # Run with small parameters for quick testing
    # Increase these for proper paper reproduction:
    # - distance: 3, 5, 7, 9 (paper goes up to 9)
    # - num_epochs: 1000+ (paper does this)
    # - samples_per_epoch: 10^7 (paper does this)
    
    # For a quick demo (5-10 minutes on a laptop):
    model, history, comparison = run_full_pipeline(
        distance=3,
        rounds=3,
        num_epochs=15,
        samples_per_epoch=3000,
        eval_samples=2000,
    )
    
    print("\n\nTo train a bigger/better model, increase parameters in main.py")
    print("For paper-level performance, use num_epochs=1000, samples_per_epoch=1000000")
