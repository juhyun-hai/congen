# ConGen: Equipment Foundation Model

A foundation model for industrial equipment fault diagnosis through continuous domain generation (ConGen).

## 🔬 Project Overview

ConGen is a transformer-based foundation model designed to handle fault diagnosis across multiple industrial equipment types and domains. The model uses domain adaptation techniques to learn equipment-agnostic representations while maintaining high performance on specific fault classification tasks.

### Key Features

- **Multi-domain learning**: Trains on 13 different industrial datasets simultaneously
- **Domain adaptation**: Uses adversarial training to learn domain-invariant features
- **Transformer architecture**: Modern attention-based model for sequential signal processing
- **Comprehensive evaluation**: Includes domain shift analysis and transfer learning metrics
- **Production-ready**: Built with PyTorch Lightning for scalability and reproducibility

## 📊 Datasets

The project includes 13 industrial bearing and motor fault diagnosis datasets:

- CWRU, HAI_motor, HAI_small_bearing_SR12800, HIT_SM_Self, HIT_SM_SpectraQuest_MFS
- IMS, KAIST2023, KAIST_25, MCC, MFPT_SR48828, Paderborn, Torino, XJTU

Each dataset contains:
- `X.npy`: Signal data
- `Y.npy`: Fault class labels
- `D.npy`: Domain labels
- `fs.npy`: Sampling frequency

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Create virtual environment (already exists)
source venv/bin/activate

# Install additional dependencies if needed
pip install -r requirements.txt
```

### 2. Verify Installation

```bash
python quick_start.py
```

This script will test data loading, model creation, and basic training setup.

### 3. Run a Quick Test

```bash
python train.py --config small --max-epochs 2 --experiment-name quick-test
```

### 4. Full Training

```bash
python train.py --config baseline --experiment-name baseline-run
```

## 📖 Usage

### Training

```bash
# Basic training with default settings
python train.py

# Custom configuration
python train.py --config large --max-epochs 200 --experiment-name large-model

# Resume from checkpoint
python train.py --resume path/to/checkpoint.ckpt

# Custom hyperparameters
python train.py --batch-size 64 --learning-rate 0.0001
```

### Evaluation

```bash
# Evaluate on test set
python evaluate.py --checkpoint path/to/checkpoint.ckpt

# Evaluate specific split with plots
python evaluate.py --checkpoint path/to/checkpoint.ckpt --split val --save-plots

# Custom output directory
python evaluate.py --checkpoint path/to/checkpoint.ckpt --output-dir my_results
```

## 🏗️ Architecture

### Foundation Model

The ConGen foundation model consists of:

1. **Input Projection**: Projects 1D signals to model dimension
2. **Positional Encoding**: Adds position information for the transformer
3. **Transformer Layers**: Multi-head attention and feed-forward blocks
4. **Classification Head**: Outputs fault class predictions
5. **Domain Head**: Outputs domain predictions for adversarial training

### Key Components

- **Multi-head Attention**: Captures long-range dependencies in signals
- **Domain Adaptation**: Uses gradient reversal for domain-invariant features
- **Sequence Processing**: Handles variable-length signals through padding/truncation

## 📁 Project Structure

```
congen/
├── src/                          # Source code
│   ├── data/                     # Data loading and preprocessing
│   │   ├── dataset.py           # Dataset classes
│   │   └── __init__.py
│   ├── models/                   # Model architectures
│   │   ├── foundation_model.py  # Main ConGen model
│   │   └── __init__.py
│   ├── training/                 # Training utilities
│   │   ├── trainer.py           # Training loops and experiment management
│   │   └── __init__.py
│   ├── utils/                    # Utility functions
│   │   ├── metrics.py           # Evaluation metrics
│   │   └── __init__.py
│   └── __init__.py
├── INDUSTRIAL_DATA/              # Industrial datasets
├── logs/                         # Training logs
├── checkpoints/                  # Model checkpoints
├── results/                      # Evaluation results
├── train.py                      # Main training script
├── evaluate.py                   # Evaluation script
├── quick_start.py               # Quick verification script
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## ⚙️ Configuration

### Model Configurations

#### Small (Quick Testing)
- d_model: 256, layers: 3, heads: 4
- Suitable for rapid experimentation

#### Baseline (Default)
- d_model: 512, layers: 6, heads: 8
- Good balance of performance and speed

#### Large (Best Performance)
- d_model: 768, layers: 12, heads: 12
- Maximum model capacity

### Training Parameters

- **Sequence Length**: 2048 (default)
- **Learning Rate**: 1e-4 with warmup + cosine decay
- **Domain Adaptation Weight**: 0.1
- **Batch Size**: 32 (baseline), 64 (small), 16 (large)

## 📈 Experiment Tracking

ConGen uses [Weights & Biases](https://wandb.ai/) for experiment tracking:

- Automatic logging of losses, metrics, and hyperparameters
- Model checkpointing and artifact management
- Visualization of training progress
- Comparison across experiments

### Setting up W&B

```bash
wandb login
```

Or run in offline mode:
```bash
python train.py --offline
```

## 🔍 Evaluation Metrics

### Classification Metrics
- **Accuracy**: Overall classification performance
- **F1 Scores**: Macro and weighted F1 for class balance
- **Per-class Accuracy**: Performance on individual fault types
- **Confusion Matrix**: Detailed error analysis

### Domain Adaptation Metrics
- **Domain Confusion**: How well the model hides domain information
- **MMD Distance**: Maximum Mean Discrepancy between domains
- **CORAL Distance**: Correlation alignment between domains
- **Per-domain Accuracy**: Performance consistency across domains

## 🛠️ Development

### Code Structure
- Models: PyTorch Lightning modules for easy distributed training
- Data: Flexible dataset classes supporting multiple industrial formats
- Training: Comprehensive experiment management and hyperparameter tracking
- Evaluation: Rich metrics and visualization capabilities

### Testing
```bash
python quick_start.py
```

### Formatting
```bash
black src/ *.py
isort src/ *.py
```

## 🔧 Hardware Requirements

### Minimum
- CPU: Multi-core processor
- RAM: 8GB
- Storage: 5GB for datasets + model checkpoints

### Recommended
- GPU: NVIDIA GPU with 8GB+ VRAM
- RAM: 16GB+
- Storage: 20GB+ for experiments and logs

## 🚧 Current Implementation Status

- ✅ Data loading and preprocessing pipeline
- ✅ Foundation model architecture (transformer-based)
- ✅ Training framework with PyTorch Lightning
- ✅ Experiment tracking with Weights & Biases
- ✅ Comprehensive evaluation metrics
- ✅ Domain adaptation with adversarial training
- ✅ Multi-domain dataset support
- ✅ Model checkpointing and resuming
- ✅ Visualization and analysis tools

## 📚 References

This implementation builds upon research in:
- Industrial fault diagnosis
- Domain adaptation techniques
- Transformer architectures for time series
- Foundation models for signal processing

## 🤝 Contributing

1. Ensure all tests pass: `python quick_start.py`
2. Follow code formatting: `black` and `isort`
3. Add appropriate logging and documentation
4. Test with multiple configurations

## 📄 License

This project is for research and educational purposes.