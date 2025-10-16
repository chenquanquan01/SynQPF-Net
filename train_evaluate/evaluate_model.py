"""
Standalone Model Evaluation Script for SynQPF-Net
=================================================

This script allows you to evaluate a trained SynQPF-Net model on new data
without retraining. It loads a saved model checkpoint and computes evaluation
metrics on specified timestamps.

Usage:
    python evaluate_model.py --model best_HybridLoss_model.pth \
                              --data_dir ../Train_data \
                              --start_date 2021040100 \
                              --end_date 2021093018 \
                              --output results.json
"""

import torch
import argparse
import json
import os
import sys
from datetime import datetime
import pandas as pd

# Import necessary components from train_SynQPF.py
from train_SynQPF import (
    ImprovedFlexibleModel,
    GraphCast_Attn_DNN,
    compute_global_stats,
    generate_timestamps,
    scan_available_timestamps,
    check_timestamp_validity
)

# Import evaluation functions
from evaluate_prediction import evaluate_model_on_val


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Evaluate SynQPF-Net model on new data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate on specific date range (use your trained model)
  python evaluate_model.py --model best_HybridLoss_model.pth \\
                            --start_date 2021040100 --end_date 2021093018
  
  # Evaluate on all available data
  python evaluate_model.py --model best_HybridLoss_model.pth --all_data
  
  # Evaluate with custom data paths
  python evaluate_model.py --model best_HybridLoss_model.pth \\
                            --obs_path /path/to/Obs_merge \\
                            --gc_path /path/to/GraphCast_merge \\
                            --label_path /path/to/Label_merge \\
                            --start_date 2021040100 --end_date 2021093018
        """
    )
    
    # Model configuration
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model checkpoint (.pth file)')
    
    # Data paths
    parser.add_argument('--data_dir', type=str, default='../Train_data',
                        help='Root directory containing preprocessed data (default: ../Train_data)')
    parser.add_argument('--obs_path', type=str, default=None,
                        help='Path to CLDAS observation data (overrides --data_dir)')
    parser.add_argument('--gc_path', type=str, default=None,
                        help='Path to GraphCast data (overrides --data_dir)')
    parser.add_argument('--label_path', type=str, default=None,
                        help='Path to label data (overrides --data_dir)')
    
    # Time range selection
    time_group = parser.add_mutually_exclusive_group(required=True)
    time_group.add_argument('--start_date', type=str,
                            help='Start date (YYYYMMDDHH format, e.g., 2021040100)')
    time_group.add_argument('--all_data', action='store_true',
                            help='Evaluate on all available data')
    
    parser.add_argument('--end_date', type=str,
                        help='End date (YYYYMMDDHH format, required with --start_date)')
    
    # Model configuration
    parser.add_argument('--use_x1', type=bool, default=True,
                        help='Use CLDAS observations (X1) as input (default: True)')
    parser.add_argument('--batch_size', type=int, default=80,
                        help='Batch size for evaluation (default: 80)')
    
    # Output
    parser.add_argument('--output', type=str, default='evaluation_results.json',
                        help='Output file for evaluation results (default: evaluation_results.json)')
    parser.add_argument('--verbose', action='store_true',
                        help='Print detailed progress information')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.start_date and not args.end_date:
        parser.error("--end_date is required when --start_date is specified")
    
    return args


def setup_data_paths(args):
    """Setup and validate data paths"""
    if args.obs_path and args.gc_path and args.label_path:
        # Use custom paths
        obs_path = args.obs_path
        gc_path = args.gc_path
        label_path = args.label_path
    else:
        # Use data_dir structure
        obs_path = os.path.join(args.data_dir, 'Obs_merge')
        gc_path = os.path.join(args.data_dir, 'GraphCast_merge')
        label_path = os.path.join(args.data_dir, 'Label_merge')
    
    # Check if paths exist
    for path, name in [(obs_path, 'Observation'), (gc_path, 'GraphCast'), (label_path, 'Label')]:
        if not os.path.exists(path):
            print(f"Warning: {name} path not found: {path}")
    
    return obs_path, gc_path, label_path


def get_evaluation_timestamps(args, obs_path, gc_path, label_path, use_x1):
    """Get list of timestamps to evaluate"""
    if args.all_data:
        print("Scanning for all available data...")
        timestamps = scan_available_timestamps(obs_path, gc_path, label_path, use_x1)
        if not timestamps:
            print("Error: No valid timestamps found!")
            sys.exit(1)
    else:
        # Generate timestamps from date range
        print(f"Generating timestamps from {args.start_date} to {args.end_date}...")
        all_timestamps = generate_timestamps(args.start_date, args.end_date, freq='6H')
        
        # Filter to only include available timestamps
        timestamps = [ts for ts in all_timestamps 
                     if check_timestamp_validity(ts, obs_path, gc_path, label_path, use_x1)]
        
        if not timestamps:
            print(f"Error: No valid data found for date range {args.start_date} to {args.end_date}")
            print("Please check:")
            print("  1. Data files exist in the specified paths")
            print("  2. Date range matches available data")
            sys.exit(1)
    
    return timestamps


def load_model(model_path, device):
    """Load trained model from checkpoint"""
    print(f"\nLoading model from: {model_path}")
    
    if not os.path.exists(model_path):
        print(f"Error: Model file not found: {model_path}")
        sys.exit(1)
    
    # Initialize model architecture
    # Note: These parameters must match the trained model
    graphcast_model = GraphCast_Attn_DNN(
        input_channels=128,
        num_thresholds=3,
        num_heads=4,
        target_height=97,
        target_width=97
    )
    
    model = ImprovedFlexibleModel(graphcast_model)
    
    # Load checkpoint
    try:
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint)
        model = model.to(device)
        model.eval()
        print(f"✓ Model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        print("\nTroubleshooting:")
        print("  1. Ensure the model file is not corrupted")
        print("  2. Check that model architecture matches the checkpoint")
        print("  3. Verify PyTorch version compatibility")
        sys.exit(1)
    
    return model


def main():
    """Main evaluation function"""
    args = parse_arguments()
    
    print("="*80)
    print("SynQPF-Net Model Evaluation")
    print("="*80)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Setup data paths
    obs_path, gc_path, label_path = setup_data_paths(args)
    print(f"\nData paths:")
    print(f"  Observations: {obs_path}")
    print(f"  GraphCast: {gc_path}")
    print(f"  Labels: {label_path}")
    
    # Get timestamps to evaluate
    timestamps = get_evaluation_timestamps(args, obs_path, gc_path, label_path, args.use_x1)
    print(f"\nEvaluation timestamps: {len(timestamps)}")
    if timestamps:
        print(f"  Date range: {timestamps[0]} to {timestamps[-1]}")
    
    # Compute global normalization statistics
    print(f"\nComputing global statistics for normalization...")
    global_stats = compute_global_stats(obs_path, gc_path, timestamps, use_x1=args.use_x1)
    
    # Load model
    model = load_model(args.model, device)
    
    # Run evaluation
    print(f"\n{'='*80}")
    print("Starting Evaluation")
    print(f"{'='*80}")
    print(f"Number of timestamps: {len(timestamps)}")
    print(f"Batch size: {args.batch_size}")
    print(f"Using X1 (CLDAS observations): {args.use_x1}")
    print(f"{'='*80}\n")
    
    try:
        model_metrics, gc_metrics = evaluate_model_on_val(
            model=model,
            cldas_path=obs_path,
            gc_path=gc_path,
            label_path=label_path,
            val_timestamps=timestamps,
            batch_size=args.batch_size,
            use_x1=args.use_x1,
            global_stats=global_stats
        )
    except Exception as e:
        print(f"\nError during evaluation: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Save results
    results = {
        'evaluation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'model_checkpoint': args.model,
        'num_timestamps': len(timestamps),
        'timestamp_range': {
            'start': timestamps[0] if timestamps else None,
            'end': timestamps[-1] if timestamps else None
        },
        'configuration': {
            'use_x1': args.use_x1,
            'batch_size': args.batch_size,
            'device': str(device)
        },
        'model_metrics': {str(k): v for k, v in model_metrics.items()},
        'graphcast_metrics': {str(k): v for k, v in gc_metrics.items()}
    }
    
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"\n{'='*80}")
    print("Evaluation Complete!")
    print(f"{'='*80}")
    print(f"✓ Results saved to: {args.output}")
    print(f"✓ Evaluated {len(timestamps)} timestamps")
    
    # Print summary
    print(f"\n{'='*80}")
    print("Summary of Key Metrics")
    print(f"{'='*80}")
    
    print(f"\n{'Time':<10} {'Metric':<15} {'SynQPF-Net':<15} {'GraphCast':<15} {'Improvement':<15}")
    print("-" * 80)
    
    for t in range(6):
        time_label = f"+{(t+1)*6}h"
        
        # MAE
        model_mae = model_metrics[t]['mae']
        gc_mae = gc_metrics[t]['mae']
        mae_improve = ((gc_mae - model_mae) / gc_mae * 100) if gc_mae > 0 else 0
        print(f"{time_label:<10} {'MAE (mm)':<15} {model_mae:<15.4f} {gc_mae:<15.4f} {mae_improve:>14.2f}%")
        
        # RMSE
        model_rmse = model_metrics[t]['rmse']
        gc_rmse = gc_metrics[t]['rmse']
        rmse_improve = ((gc_rmse - model_rmse) / gc_rmse * 100) if gc_rmse > 0 else 0
        print(f"{time_label:<10} {'RMSE (mm)':<15} {model_rmse:<15.4f} {gc_rmse:<15.4f} {rmse_improve:>14.2f}%")
        
        # TS@5mm
        model_ts = model_metrics[t]['threshold_5.0']['ts']
        gc_ts = gc_metrics[t]['threshold_5.0']['ts']
        ts_improve = (model_ts - gc_ts) * 100
        print(f"{time_label:<10} {'TS@5mm':<15} {model_ts:<15.4f} {gc_ts:<15.4f} {ts_improve:>14.2f}%")
        
        if t < 5:  # Add separator between time steps
            print()
    
    print(f"\n{'='*80}")
    print("For detailed metrics, see:", args.output)
    print(f"{'='*80}")


if __name__ == "__main__":
    main()

