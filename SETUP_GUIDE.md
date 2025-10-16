# SynQPF-Net Setup Guide

Quick reference guide for setting up the complete SynQPF-Net pipeline.

## Step 1: Prepare GraphCast Forecast Data

### Clone GraphCast Repository
```bash
git clone https://github.com/google-deepmind/graphcast.git
cd graphcast
pip install -r requirements.txt
```

### Generate Forecasts
Follow the [`graphcast_demo.ipynb`](https://github.com/google-deepmind/graphcast/blob/main/graphcast_demo.ipynb) notebook to:
1. Load ERA5 input data
2. Load pre-trained GraphCast model
3. Generate forecasts
4. Save outputs as NetCDF files

### Expected Output
- Files: `prediction_40step_YYYYMMDDHH.nc`
- Location: `Data/Graphcast/`
- Coverage: 2019-2021 warm seasons (April-September), every 6 hours

## Step 2: Prepare CLDAS Observation Data

Download CLDAS hourly precipitation data from CMA:
- Files: `*-YYYYMMDDHH.nc`
- Location: `Data/Obs/`
- Coverage: Same as GraphCast data

## Step 3: Run Preprocessing Pipeline

### Quick Start
```bash
cd preprocess
python run_preprocessing.py
```

### Output
Preprocessed data will be saved to:
- `Train_data/GraphCast_merge/`: GraphCast features
- `Train_data/Obs_merge/`: CLDAS observations
- `Train_data/Label_merge/`: Prediction labels

## Step 4: Train SynQPF-Net Model

### Configuration
Edit `train_evaluate/train_SynQPF.py`:
```python
# For full dataset (paper settings)
USE_PAPER_SPLIT = True

# For small experimental dataset
USE_PAPER_SPLIT = False
```

### Train
```bash
cd train_evaluate
python train_SynQPF.py
```

### Output
- Model: `best_HybridLoss_model.pth`
- Curves: `training_curves.png`
- Metrics: `test_evaluation_results.json`

## Quick Troubleshooting

**Problem**: No GraphCast data
**Solution**: Run GraphCast inference first (see Step 1)

**Problem**: CUDA out of memory
**Solution**: Reduce `batch_size` in `train_SynQPF.py`

**Problem**: No valid timestamps found
**Solution**: Ensure all three data files exist for each timestamp

For detailed documentation, see [README.md](README.md)

