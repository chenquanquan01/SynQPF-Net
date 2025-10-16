# SynQPF-Net Model Evaluation Guide

Quick reference for evaluating trained models on new data.

## Quick Start

### Evaluate on 2021 test data

```bash
python evaluate_model.py --model best_HybridLoss_model.pth \
                          --start_date 2021040100 \
                          --end_date 2021093018
```

### Evaluate on all available data

```bash
python evaluate_model.py --model best_HybridLoss_model.pth --all_data
```

## Common Usage Patterns

### 1. Evaluate on New Year's Data

After preprocessing 2022 data:

```bash
python evaluate_model.py --model best_HybridLoss_model.pth \
                          --start_date 2022040100 \
                          --end_date 2022093018 \
                          --output 2022_results.json
```

### 2. Evaluate on Specific Weather Event

```bash
# Example: June 2021 heavy rainfall event
python evaluate_model.py --model best_HybridLoss_model.pth \
                          --start_date 2021060100 \
                          --end_date 2021063018 \
                          --output june_2021_event.json
```

### 3. Test Different Model Checkpoints

```bash
# Test epoch 10 model
python evaluate_model.py --model checkpoint_epoch10.pth \
                          --start_date 2021040100 \
                          --end_date 2021093018 \
                          --output epoch10_results.json

# Test epoch 20 model
python evaluate_model.py --model checkpoint_epoch20.pth \
                          --start_date 2021040100 \
                          --end_date 2021093018 \
                          --output epoch20_results.json

# Compare results
diff epoch10_results.json epoch20_results.json
```

### 4. Evaluate with Different Data Sources

```bash
python evaluate_model.py --model best_HybridLoss_model.pth \
                          --obs_path /data/new_obs/Obs_merge \
                          --gc_path /data/new_gc/GraphCast_merge \
                          --label_path /data/new_labels/Label_merge \
                          --start_date 2023040100 \
                          --end_date 2023093018
```

### 5. Low Memory Systems

```bash
# Reduce batch size for systems with limited GPU memory
python evaluate_model.py --model best_HybridLoss_model.pth \
                          --batch_size 20 \
                          --start_date 2021040100 \
                          --end_date 2021093018
```

## Understanding Output

The evaluation script prints a summary table:

```
Time       Metric          SynQPF-Net      GraphCast       Improvement    
--------------------------------------------------------------------------------
+6h        MAE (mm)        2.3456          2.8901          +18.84%
+6h        RMSE (mm)       4.5678          5.2345          +12.75%
+6h        TS@5mm          0.4567          0.3890          +6.77%
```

**Interpretation:**
- **Positive improvement**: Model performs better than GraphCast
- **MAE/RMSE lower is better**: Less prediction error
- **TS/POD/HSS higher is better**: Better detection accuracy

## Troubleshooting

### Error: "No valid timestamps found"

**Cause**: Data files missing for specified date range

**Solution:**
```bash
# Check what data is available
ls ../Train_data/GraphCast_merge/ | grep merged_Graphcast

# Use --all_data to automatically find available dates
python evaluate_model.py --model best_HybridLoss_model.pth --all_data
```

### Error: "Model file not found"

**Cause**: Incorrect path to model checkpoint

**Solution:**
```bash
# Check available models
ls *.pth

# Use correct path
python evaluate_model.py --model ./models/best_HybridLoss_model.pth ...
```

### Error: "CUDA out of memory"

**Cause**: Insufficient GPU memory

**Solution:**
```bash
# Reduce batch size
python evaluate_model.py --model best_HybridLoss_model.pth \
                          --batch_size 20 \  # or 10, 5
                          --start_date 2021040100 \
                          --end_date 2021093018
```

### Error: "Architecture mismatch"

**Cause**: Model was trained with different architecture

**Solution:**
- Ensure you're using the correct model file
- Check that model architecture in `evaluate_model.py` matches training configuration
- If you modified the architecture during training, update `evaluate_model.py` accordingly

## Advanced Usage

### Batch Evaluation Script

Create a script to evaluate multiple models:

```bash
#!/bin/bash
# eval_all_models.sh

for model in epoch*.pth; do
    echo "Evaluating $model"
    python evaluate_model.py --model $model \
                              --start_date 2021040100 \
                              --end_date 2021093018 \
                              --output "${model%.pth}_results.json"
done

echo "All evaluations complete!"
```

### Parse Results with Python

```python
import json
import pandas as pd

# Load results
with open('evaluation_results.json', 'r') as f:
    results = json.load(f)

# Extract metrics for specific forecast period
t6h_metrics = results['model_metrics']['0']  # +6h forecast

print(f"MAE at +6h: {t6h_metrics['mae']:.4f} mm")
print(f"TS@5mm at +6h: {t6h_metrics['threshold_5.0']['ts']:.4f}")

# Compare across forecast periods
forecast_periods = ['+6h', '+12h', '+18h', '+24h', '+30h', '+36h']
mae_values = [results['model_metrics'][str(i)]['mae'] for i in range(6)]

df = pd.DataFrame({
    'Forecast Period': forecast_periods,
    'MAE (mm)': mae_values
})
print(df)
```

## Integration with Research Workflow

### Typical Research Workflow

```bash
# 1. Preprocess data for multiple years
cd ../preprocess
python run_preprocessing.py  # Processes 2019-2021 data

# 2. Train model
cd ../train_evaluate
python train_SynQPF.py  # Trains on 2019-2020, tests on 2021

# 3. Evaluate on validation set
python evaluate_model.py --model best_HybridLoss_model.pth \
                          --start_date 2021040100 \
                          --end_date 2021093018 \
                          --output paper_test_results.json

# 4. If new data available, test generalization
python evaluate_model.py --model best_HybridLoss_model.pth \
                          --start_date 2022040100 \
                          --end_date 2022093018 \
                          --output generalization_test.json

# 5. Analyze results
python analyze_results.py paper_test_results.json generalization_test.json
```

## Tips for Best Results

1. **Use consistent data**: Ensure test data is preprocessed with the same pipeline
2. **Match training config**: Use same `use_x1` setting as during training
3. **Allow warm-up**: First few timestamps may have slightly different metrics due to data loading
4. **Save intermediate results**: Use descriptive output filenames for later comparison
5. **Monitor GPU usage**: Use `nvidia-smi` to check if GPU is being utilized efficiently

## Getting Help

For detailed documentation, see the main README at `../preprocess/README.md`

For issues or questions:
- Check that preprocessing completed successfully
- Verify model checkpoint is not corrupted
- Ensure all dependencies are installed correctly
- Review error messages carefully - they usually indicate the specific problem

