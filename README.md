# SynQPF-Net

**SynQPF-Net** (Synergistic Quantitative Precipitation Forecasting Network) is a deep learning-based precipitation forecasting system that synergistically combines GraphCast global forecast data with CLDAS observation data for high-accuracy quantitative precipitation forecasting.

## Overview

SynQPF-Net employs a dual-input architecture that fuses:
- **GraphCast Forecast Data** (X2): Global weather forecast model output at 0.25° resolution
- **CLDAS Observation Data** (X1): High-resolution precipitation observations over China at 0.0625° resolution

Through ConvLSTM temporal modeling and multi-head attention mechanisms, the model forecasts 6-hour accumulated precipitation for lead times of 6-36 hours.

## Key Features

- **Dual-stream architecture**: Combines global NWP forecasts with local high-resolution observations
- **ConvLSTM temporal modeling**: Captures temporal evolution of weather patterns
- **Multi-head attention**: Focuses on critical spatial features
- **Hybrid loss function**: Combines Dice Loss (for classification) and MSE (for regression)
- **Flexible evaluation**: Comprehensive metrics including TS, ETS, POD, FAR, HSS

## Quick Start

### Requirements

- Python 3.7+
- PyTorch 1.8+
- NumPy, Pandas, NetCDF4, Matplotlib
- CUDA (optional, for GPU acceleration)

### Installation

```bash
# Clone the repository
git clone https://github.com/chenquanquan01/SynQPF-Net.git
cd SynQPF-Net

# Install dependencies
pip install torch numpy pandas netCDF4 matplotlib
```

### Usage Workflow

#### Step 1: Prepare Data

**Important Notes**:
- **GraphCast forecast data** cannot be directly downloaded and must be generated using the official GraphCast model
- **Sample preprocessed data** is provided in `Graphcast_npy/` for demonstration (~5 MB)
- **CLDAS observation data** is NOT included (redistribution restricted by China Meteorological Administration)

**Data Preparation Steps**:

1. **Generate GraphCast forecasts** (required for training):
   - **Sample preprocessed data** provided in `Graphcast_npy/` for demonstration (~5 MB)
   - For full training data, follow the official [GraphCast tutorial](https://github.com/google-deepmind/graphcast)
   - Generate forecasts using ERA5 initial conditions
   - Place output NetCDF files in `Data/GraphCast/`
   - Expected format: `prediction_40step_YYYYMMDDHH.nc`

2. **Prepare Your Observation Data** (required for training):
   - **Option A**: Use CLDAS data (obtain from China Meteorological Administration)
   - **Option B**: Use your own high-resolution precipitation observations
   - Place files in `Data/Obs/`
   - Ensure temporal coverage matches GraphCast data
   - **Note**: CLDAS data cannot be redistributed; users must obtain it independently

See detailed instructions in the [Data Preparation Section](#data-preparation) below.

#### Step 2: Data Preprocessing

```bash
cd preprocess
python run_preprocessing.py
```

This pipeline includes 6 steps:
1. Slice GraphCast data
2. Combine GraphCast data
3. Slice CLDAS observation data
4. Combine CLDAS observation data
5. Generate label data
6. Filter precipitation samples

Output: Processed data in `Train_data/` directory

#### Step 3: Train Model

```bash
cd train_evaluate
python train_SynQPF.py
```

**Configuration options** (modify at the beginning of `train_SynQPF.py`):

```python
# Data split strategy
USE_PAPER_SPLIT = True  # True: Use paper split (2019-2020 train, 2021 test)
                        # False: Automatic 80/20 split (for small datasets)

# Model configuration
use_x1 = True          # True: Dual-input mode (X1 + X2)
                       # False: Single-input mode (X2 only)
```

**Output files**:
- `best_HybridLoss_model.pth`: Best model checkpoint (saved locally, not in repo)
- `training_curves.png`: Training loss curves
- `test_evaluation_results.json`: Test set evaluation metrics

**Note**: Pre-trained model weights are NOT provided. Users must train the model with their own data.

#### Step 4: Evaluate Model

After training, evaluate your trained model:

```bash
cd train_evaluate

# Evaluate on specific date range
python evaluate_model.py --model best_HybridLoss_model.pth \
                          --start_date 2021040100 \
                          --end_date 2021093018 \
                          --output results.json

# Evaluate on all available data
python evaluate_model.py --model best_HybridLoss_model.pth \
                          --all_data \
                          --output all_results.json
```

**Note**: You must train the model first (Step 3) before evaluation.

## Project Structure

```
SynQPF-Net/
├── Data/                          # Raw data
│   ├── GraphCast/                 # GraphCast forecast .nc files
│   └── Obs/                       # CLDAS observation .nc files
├── preprocess/                    # Preprocessing scripts
│   ├── run_preprocessing.py       # Main preprocessing pipeline
│   ├── handle_Graphcast_nc.py     # Process GraphCast NetCDF files
│   ├── combined_GraphCast_npy.py  # Combine GraphCast slices
│   ├── handle_precip_obs.py       # Process CLDAS observations
│   ├── combined_Obs_npy.py        # Combine CLDAS slices
│   ├── combined_label.py          # Generate labels
│   └── precipitation_samples.py   # Filter samples
├── train_evaluate/                # Training and evaluation
│   ├── train_SynQPF.py            # Training script
│   ├── evaluate_model.py          # Evaluation script
│   ├── evaluate_prediction.py     # Evaluation utilities
│   └── EVALUATION_GUIDE.md        # Evaluation documentation
├── Train_data/                    # Preprocessed training data
│   ├── Obs_merge/                 # Merged CLDAS data
│   ├── GraphCast_merge/           # Merged GraphCast data
│   └── Label_merge/               # Label data
├── Graphcast_npy/                 # Sample preprocessed data (~5MB)
├── check_project.py               # Project configuration checker
└── README.md                      # This file

Note: Model checkpoints (*.pth) are excluded from repository
```

## Data Preparation

### Provided Sample Data

This repository includes **sample preprocessed GraphCast data** for demonstration purposes:
- 4 example slice files in `Graphcast_npy/` (~5 MB total)
- Demonstrates data format after preprocessing
- Allows you to test data loading and model components
- Date: 2020062512

**Note**: 
- Original large NetCDF files (~26 GB) are NOT included to keep repository lightweight
- CLDAS observation data is NOT included due to redistribution restrictions
- Pre-trained model weights are NOT included - users must train with their own data
- Users need to generate/obtain full datasets for training

### GraphCast Forecast Data

**Note**: GraphCast data must be generated using the official model; it cannot be directly downloaded. Sample files are provided to get you started.

**Step-by-step guide**:

1. **Set up GraphCast**:
```bash
git clone https://github.com/google-deepmind/graphcast.git
cd graphcast
pip install -r requirements.txt
```

2. **Download prerequisites**:
   - ERA5 reanalysis data (initial conditions)
   - GraphCast pre-trained model checkpoints
   - StaticFeatures data for normalization

3. **Generate forecasts**:
   - Follow the [graphcast_demo.ipynb](https://github.com/google-deepmind/graphcast/blob/main/graphcast_demo.ipynb) tutorial
   - Generate 40-step (240-hour) forecasts
   - Save output as NetCDF files

4. **Place in data directory**:
```
Data/GraphCast/prediction_40step_2020062512.nc
Data/GraphCast/prediction_40step_2020062518.nc
...
```

**Required variables in NetCDF**:
- `temperature` (at 500hPa, 700hPa, 850hPa)
- `geopotential` (at 500hPa, 700hPa, 850hPa)
- `specific_humidity` (at 500hPa, 700hPa, 850hPa)
- `u_component_of_wind` (at 500hPa, 850hPa, 10m)
- `v_component_of_wind` (at 500hPa, 850hPa, 10m)
- `2m_temperature`
- `total_precipitation_6hr`

### Observation Data (User-Provided)

**IMPORTANT**: Observation data is NOT included in this repository and must be obtained separately.

#### Option A: CLDAS Data (Recommended for China Region)

**Restrictions**: 
- ⚠️ CLDAS data cannot be redistributed per CMA policy
- Users must obtain access independently from China Meteorological Administration

**Specifications**:
- Product: CLDAS-V2.0 hourly precipitation
- Resolution: 0.0625° (~6-7 km)
- Coverage: China region
- Frequency: Hourly

**Naming convention**:
```
Z_NAFP_C_BABJ_YYYYMMDDHHMMSS_P_CLDAS_NRT_ASI_0P0625_HOR-PRE-YYYYMMDDHH.nc
```

Place all files in `Data/Obs/` directory.

#### Option B: Your Own Observation Data

You can adapt the code to use your own high-resolution precipitation observations:

**Requirements**:
- NetCDF format preferred (or modify preprocessing scripts)
- Hourly temporal resolution
- Spatial coverage matching your region of interest
- Higher resolution than GraphCast (for downscaling benefit)

**Code Modifications Needed**:
- Update `preprocess/handle_precip_obs.py` to read your data format
- Adjust spatial domain in preprocessing scripts
- Modify data loading in `train_evaluate/train_SynQPF.py` if needed

## Model Architecture

### Dual-Input Encoder

**X1 Branch** (High-resolution CLDAS):
- Input: 6 timesteps × 1 channel × 97×97
- Encoder: Conv2D → BatchNorm → ReLU
- Temporal: 2-layer ConvLSTM (64 channels)

**X2 Branch** (Low-resolution GraphCast):
- Input: 6 timesteps × 10 channels × 25×25
- Encoder: Conv2D → BatchNorm → ReLU
- Temporal: 2-layer ConvLSTM (64 channels)
- Upsampler: ConvTranspose2D → 97×97

### Feature Fusion

- Concatenate X1 and X2 features: 128 channels
- Fusion processor: Conv2D blocks with BatchNorm and ReLU

### Prediction Head (U-Net Decoder)

- **Encoder path**: ResBlocks with MaxPooling (64→128→256 channels)
- **Decoder path**: ConvTranspose2D with skip connections
- **Attention gates**: Multi-head spatial attention at each decoder level
- **Output heads**:
  - Classification: 3 thresholds × 6 timesteps × 97×97 (binary precipitation occurrence)
  - Regression: 6 timesteps × 97×97 (continuous precipitation values)

### Loss Function

**Hybrid Loss** = 0.6 × Dice Loss + 0.4 × MSE Loss

- **Dice Loss**: For precipitation occurrence classification at thresholds [1mm, 5mm, 10mm]
- **MSE Loss**: For continuous precipitation amount regression (log-space)
- **Time weighting**: Higher weights for shorter lead times [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]

## Evaluation Metrics

### Continuous Metrics
- **MAE** (Mean Absolute Error): Average absolute difference in mm
- **RMSE** (Root Mean Square Error): Penalizes large errors

### Categorical Metrics (at thresholds: 1mm, 5mm, 10mm)

- **TS** (Threat Score / CSI): Ratio of correct forecasts to total events
- **ETS** (Equitable Threat Score): TS adjusted for random hits
- **POD** (Probability of Detection): Hit rate for precipitation events
- **FAR** (False Alarm Ratio): Proportion of false alarms
- **HSS** (Heidke Skill Score): Accuracy relative to random forecast
- **Bias Score**: Ratio of forecast to observed frequency

## Configuration Options

### In `train_SynQPF.py`:

```python
# Data split
USE_PAPER_SPLIT = True     # Use paper's temporal split
use_x1 = True              # Use CLDAS observations

# Training
num_epochs = 30            # Number of training epochs
batch_size = 80            # Batch size (reduce if CUDA OOM)

# Model
input_channels = 128       # Feature channels after fusion
num_thresholds = 3         # Classification thresholds
num_heads = 4              # Attention heads

# Loss
thresholds = [1.0, 5.0, 10.0]  # Precipitation thresholds (mm/6h)
class_weight = 0.6             # Weight for classification loss
reg_weight = 0.4               # Weight for regression loss
```

## Troubleshooting

### Issue: "No valid timestamps found"
**Cause**: Missing preprocessed data files  
**Solution**: 
- Obtain CLDAS observation data (see [DATA_POLICY.md](DATA_POLICY.md))
- Complete preprocessing step
- Ensure all three files exist for each timestamp:
  - `merged_Graphcast_YYYYMMDDHH.npy`
  - `merged_Obs_YYYYMMDDHH.npy`
  - `merged_Label_YYYYMMDDHH.npy`

### Issue: CUDA out of memory
**Cause**: Batch size too large for GPU  
**Solution**: Reduce `batch_size` in `train_SynQPF.py` (e.g., 80 → 40 → 20)

### Issue: "GraphCast data not found"
**Cause**: GraphCast forecasts not generated  
**Solution**: 
- Sample preprocessed slices are provided in `Graphcast_npy/` for testing
- For full training, generate GraphCast forecasts following the guide above
- Place generated `.nc` files in `Data/GraphCast/` and run preprocessing

### Issue: "CLDAS data not available"
**Cause**: CLDAS data not included in repository  
**Solution**: 
- See [DATA_POLICY.md](DATA_POLICY.md) for obtaining CLDAS data
- Contact China Meteorological Administration for access
- Or adapt code to use your own observation data

### Issue: Model checkpoint not found
**Cause**: Model has not been trained yet  
**Solution**: 
- Train the model first using `train_SynQPF.py`
- Model will be saved as `best_HybridLoss_model.pth` in the training directory
- Pre-trained models are NOT provided in this repository

## Expected Performance

When trained on 2019-2020 data and tested on 2021 warm season (April-September) over China, the model can achieve performance similar to:

| Lead Time | MAE (mm) | RMSE (mm) | TS@5mm | POD@5mm | FAR@5mm |
|-----------|----------|-----------|--------|---------|---------|
| +6h       | ~0.40    | ~1.15     | ~0.68  | ~0.75   | ~0.18   |
| +12h      | ~0.58    | ~1.52     | ~0.61  | ~0.69   | ~0.23   |
| +18h      | ~0.71    | ~1.84     | ~0.55  | ~0.64   | ~0.28   |
| +24h      | ~0.83    | ~2.12     | ~0.49  | ~0.58   | ~0.32   |
| +30h      | ~0.94    | ~2.38     | ~0.44  | ~0.53   | ~0.36   |
| +36h      | ~1.04    | ~2.61     | ~0.40  | ~0.49   | ~0.39   |

*Note: Actual performance will vary depending on your training data, region, and configuration. These are reference values only.*

## Citations

If you use this project, please cite the relevant data sources:

**GraphCast**:
```bibtex
@article{lam2023learning,
  title={Learning skillful medium-range global weather forecasting},
  author={Lam, Remi and Sanchez-Gonzalez, Alvaro and Willson, Matthew and 
          Wirnsberger, Peter and Fortunato, Meire and Alet, Ferran and 
          Petersen, Suman and others},
  journal={Science},
  volume={382},
  number={6677},
  pages={1416--1421},
  year={2023},
  publisher={American Association for the Advancement of Science}
}
```

**ERA5**:
```bibtex
@article{hersbach2020era5,
  title={The ERA5 global reanalysis},
  author={Hersbach, Hans and Bell, Bill and Berrisford, Paul and 
          Hirahara, Shoji and Hor{\'a}nyi, Andr{\'a}s and 
          Mu{\~n}oz-Sabater, Joaqu{\'\i}n and others},
  journal={Quarterly Journal of the Royal Meteorological Society},
  volume={146},
  number={730},
  pages={1999--2049},
  year={2020}
}
```

**CLDAS**: Please cite according to China Meteorological Administration requirements.

## License

- **GraphCast Model**: CC BY-NC-SA 4.0 (Non-commercial use)
- **GraphCast Code**: Apache License 2.0
- **This Project**: [Please specify your license]

## Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Open a Pull Request

## Contact

For questions or suggestions:
- Open a GitHub Issue
- Email: [Your contact email]

## Acknowledgments

This project builds upon:
- [GraphCast](https://github.com/google-deepmind/graphcast) by Google DeepMind
- [ERA5](https://www.ecmwf.int/en/forecasts/datasets/reanalysis-datasets/era5) by ECMWF
- CLDAS by China Meteorological Administration

Special thanks to the open-source community for their invaluable tools and resources.

---

**Last Updated**: October 2025

**Disclaimer**: Forecasts generated by this model are for research purposes only and should not replace official weather warnings or advisories.
