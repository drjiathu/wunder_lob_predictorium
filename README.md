# Wunder LOB Predictorium

A machine learning solution for predicting future price movements based on Limit Order Book (LOB) data and recent trades. This project implements a GRU-based sequence model for high-frequency trading prediction tasks.

## Project Overview

This is a complete implementation for the Wunder Challenge 2 competition, featuring:
- **GRU-based neural network** for sequence modeling
- **Memory-efficient training** with multiple data loading strategies
- **ONNX model export** for optimized inference
- **Feature normalization** for improved model performance
- **Weighted Pearson correlation** evaluation metric
- **GPU/CPU flexible inference** support

## Project Structure

```
wunder_lob_predictorium/
├── app/
│   ├── datasets.py       # Data loading (MMap, Streaming modes)
│   ├── model.py          # GRU model and PredictionModel class
│   ├── objects.py        # Core objects (DataPoint, FeatureNormalizer, Scorer)
│   ├── trainer.py        # Training pipeline with ONNX export
│   └── utils.py          # Utility functions and metrics
├── datasets/
│   ├── train.parquet     # Training data (10,721 sequences)
│   └── valid.parquet     # Validation data (1,444 sequences)
├── checkpoints/          # Saved models and normalizer parameters
├── example_solution/     # Baseline solution reference
├── run.py               # Main entry point for training and inference
├── challenge_readme.md  # Original challenge description
└── README.md            # This file
```

## Features

### Model Architecture

- **MyModel**: 3-layer GRU with 64 hidden units
- **Input**: 32 features (LOB prices, volumes, trade data)
- **Output**: 2 targets (t0, t1) representing future price movements
- **Sequence length**: 100 time steps
- **Dropout**: Configurable (default 0.0)
- **Weight initialization**: Xavier uniform for linear layers, orthogonal for GRU

### Data Loading Strategies

The project supports three training modes for different memory constraints:

1. **Memory-mapped mode (Recommended)**
   - Uses memory-mapped files for efficient data access
   - Supports feature normalization
   - Best balance between speed and memory usage

2. **Streaming mode**
   - Minimal memory footprint
   - Reads data on-the-fly from Parquet files
   - Does not support normalization

3. **Hybrid mode**
   - Creates cache first, then trains
   - Includes feature normalization
   - Best for repeated training runs

### Feature Normalization

- **FeatureNormalizer**: Standardizes features using running statistics
- Computes mean and standard deviation across all training sequences
- Applied consistently during training and inference
- Saved to `checkpoints/feature_normalizer.npz`

### Inference Optimization

- **ONNX Export**: Models are exported to ONNX format for faster inference
- **Device Selection**: Configurable GPU/CPU inference
  - `use_gpu=False` (default): CPU inference, recommended for single-sample prediction
  - `use_gpu=True`: GPU inference, better for batch processing
- **Session Optimization**: Configured for optimal single-threaded performance

## Installation

### Requirements

```bash
pip install torch numpy pandas pyarrow onnx onnxruntime tqdm
```

### Optional (for GPU support)

```bash
pip install onnxruntime-gpu
```

## Quick Start

### Training

Run the training script with interactive mode selection:

```bash
python run.py --train
```

You'll be prompted to choose a training mode:
1. Memory-mapped mode (recommended)
2. Streaming mode (minimal memory)
3. Hybrid mode (cache + train)

The training process will:
- Load and preprocess the data
- Train the GRU model for multiple epochs
- Save checkpoints and the best model
- Export the final model to ONNX format
- Save feature normalization parameters

### Inference

Test the trained model on validation data:

```bash
python run.py
```

This will:
- Load the ONNX model from `example_solution/baseline.onnx`
- Run predictions on `datasets/valid.parquet`
- Calculate and display the weighted Pearson correlation score

## Model Training Details

### Hyperparameters

- **Learning rate**: 0.001 (with ReduceLROnPlateau scheduler)
- **Batch size**: 256
- **Epochs**: 10
- **Optimizer**: Adam
- **Loss function**: MSE (Mean Squared Error)
- **Gradient clipping**: 1.0

### Training Pipeline

1. **Data preparation**: Load sequences with 100-step context window
2. **Feature normalization**: Fit normalizer on training data
3. **Model training**: Train GRU with early stopping
4. **Validation**: Evaluate using weighted Pearson correlation
5. **Export**: Save best model as PyTorch checkpoint and ONNX format

### Memory Optimization

- Memory usage reporting at key stages
- Efficient data loading with memory mapping
- Gradient accumulation support
- Checkpoint saving to prevent memory leaks

## Evaluation Metric

The model is evaluated using **Weighted Pearson Correlation Coefficient**:

- Predictions are clipped to [-6, 6] range
- Correlation is weighted by absolute target values
- Emphasizes performance on larger price movements
- Final score is the average across both targets (t0, t1)

Implementation: `app.trainer.calculate_weighted_correlation()`

## File Descriptions

### Core Modules

- **app/model.py**:
  - `MyModel`: PyTorch GRU implementation
  - `PredictionModel`: ONNX inference wrapper with state management

- **app/datasets.py**:
  - `MMapLOBDataset`: Memory-mapped dataset for efficient loading
  - `StreamingLOBDataset`: Streaming dataset for minimal memory usage

- **app/objects.py**:
  - `DataPoint`: Data structure for market state
  - `FeatureNormalizer`: Feature standardization
  - `ScorerStepByStep`: Evaluation scorer

- **app/trainer.py**:
  - `train_with_memory_efficiency()`: Main training loop
  - `export_onnx_model_safe()`: ONNX export utility

- **app/utils.py**:
  - Utility functions for memory reporting, seeding, etc.

### Entry Point

- **run.py**: Main script with training and inference modes

## Usage Examples

### Custom Training

```python
from app.trainer import train_with_memory_efficiency

# Train with default settings
train_with_memory_efficiency()
```

### Custom Inference

```python
from app.model import PredictionModel
from app.objects import ScorerStepByStep

# Load model (CPU inference)
model = PredictionModel(model_path="path/to/model.onnx", use_gpu=False)

# Score on validation data
scorer = ScorerStepByStep("datasets/valid.parquet")
results = scorer.score(model)
print(f"Score: {results['weighted_pearson']:.6f}")
```

### Using GPU for Inference

```python
# Enable GPU inference (if available)
model = PredictionModel(model_path="path/to/model.onnx", use_gpu=True)
```

Note: For single-sample inference (current use case), CPU is typically faster due to data transfer overhead.

## Performance Tips

1. **Training**:
   - Use memory-mapped mode for best performance
   - Monitor memory usage with built-in reporting
   - Adjust batch size based on available RAM

2. **Inference**:
   - Use CPU for single-sample predictions
   - Use GPU only for batch inference (batch_size >= 32)
   - ONNX format provides ~2-3x speedup over PyTorch

3. **Data**:
   - Cache preprocessed data for repeated experiments
   - Use streaming mode if memory is limited
   - Feature normalization improves model convergence

## Challenge Details

For the original challenge description, rules, and submission guidelines, see [challenge_readme.md](challenge_readme.md).

## License

This project is developed for the Wunder Challenge 2 competition.

## Acknowledgments

- Baseline solution generated with LLM assistance
- Challenge provided by Wunder
