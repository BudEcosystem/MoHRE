# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MoHRE (Model of Hierarchical Reasoning) is a PyTorch-based deep learning project implementing a novel recurrent architecture for complex reasoning tasks. The model uses a hierarchical design with high-level reasoning and low-level processing modules to solve puzzles like ARC (Abstraction and Reasoning Corpus), Sudoku, and Mazes.

## Essential Commands

### Training
```bash
# Single GPU training
python pretrain.py

# Multi-GPU training (8 GPUs)
torchrun --nproc-per-node 8 pretrain.py

# Resume training from checkpoint
torchrun --nproc-per-node 8 pretrain.py checkpoint=path/to/checkpoint.pth

# Custom configuration
python pretrain.py arch=hrm_v1 data_filter=arc data.train_split=0.8
```

### Evaluation
```bash
# Evaluate a checkpoint
torchrun --nproc-per-node 8 evaluate.py checkpoint=path/to/checkpoint.pth

# Evaluate with custom settings
python evaluate.py checkpoint=path/to/checkpoint.pth data_filter=sudoku
```

### Dataset Building
```bash
# Build ARC dataset
python dataset/build_arc_dataset.py

# Build Sudoku dataset
python dataset/build_sudoku_dataset.py --num_train 100000 --num_test 5000

# Build Maze dataset
python dataset/build_maze_dataset.py
```

### Development
```bash
# Install dependencies
pip install -r requirements.txt

# Install FlashAttention (optional but recommended)
pip install ninja
pip install --no-build-isolation flash-attn==2.5.8

# View interactive puzzle visualizer
# Open puzzle_visualizer.html in a web browser
```

## Architecture Overview

### Core Components

1. **Models** (`models/`)
   - `hrm.py`: Main Hierarchical Reasoning Model implementation
   - `blocks.py`: Building blocks (attention, MLP, normalization)
   - `sparse_embed.py`: Sparse embedding implementation
   - `losses.py`: Custom loss functions including ACT loss

2. **Configuration** (`config/`)
   - Uses Hydra for configuration management
   - `cfg_pretrain.yaml`: Main training configuration
   - `arch/hrm_v1.yaml`: Model architecture specification
   - Configurations can be overridden via command line

3. **Dataset Handling**
   - `puzzle_dataset.py`: Main dataset class for loading puzzles
   - `dataset/`: Scripts for building different puzzle datasets
   - Supports ARC, Sudoku, and Maze puzzles
   - Data stored in `data/` directory (create if not exists)

4. **Training Pipeline**
   - `pretrain.py`: Main training script with distributed training support
   - Integrates with Weights & Biases for experiment tracking
   - Supports gradient accumulation and mixed precision training
   - Automatic checkpoint saving and resuming

5. **Evaluation**
   - `evaluate.py`: Evaluation script for trained models
   - `arc_eval.ipynb`: Jupyter notebook for ARC evaluation
   - Supports multi-GPU evaluation

### Key Design Patterns

- **Hierarchical Processing**: High-level module handles abstract reasoning, low-level module processes detailed features
- **Recurrent Architecture**: Uses cycles to iteratively refine predictions
- **Sparse Representations**: Efficient handling of puzzle grids with sparse embeddings
- **Configurable Components**: Most hyperparameters exposed through Hydra configs

### Important Technical Details

- Requires CUDA 11.8+ and PyTorch 2.0+
- Uses custom optimizer `adam-atan2` for improved training stability
- Implements Adaptive Computation Time (ACT) for variable computation
- Position encodings: RoPE or learned positional embeddings
- Model checkpoint format includes both model weights and optimizer state

## Data Flow

1. Puzzles loaded from JSON files in `data/` directory
2. Converted to sparse tensor representations
3. Processed through hierarchical model with configurable cycles
4. Loss computed using combination of prediction loss and ACT penalty
5. Results logged to Weights & Biases and local checkpoint files

## Experiment Tracking

- Weights & Biases integration enabled by default
- Disable with `--offline` flag
- Logs include loss curves, accuracy metrics, and sample predictions
- Checkpoints saved to `outputs/` directory with Hydra-generated paths