# Hierarchical Reasoning Model (HRM) - Complete Technical Documentation

## Overview

The Hierarchical Reasoning Model (HRM) is a novel recurrent transformer architecture designed for complex reasoning tasks. It introduces a hierarchical processing approach with adaptive computation time (ACT) to solve puzzles and reasoning problems of varying difficulty. The model separates high-level abstract reasoning from low-level detailed processing, allowing it to dynamically allocate computation based on problem complexity.

## Architecture Details

### Core Components

#### 1. **Hierarchical Structure**
- **High-Level (H) Module**: Handles abstract reasoning and strategy formulation
  - 4 transformer layers
  - Processes global patterns and high-level decisions
  - Updates less frequently (outer loop)
  
- **Low-Level (L) Module**: Performs detailed computations and feature extraction
  - 4 transformer layers
  - Executes multiple times per H-cycle
  - Processes fine-grained patterns and local features

#### 2. **Recurrent Processing**
```python
# Pseudocode for the core reasoning loop
for H_cycle in range(H_cycles):  # 2 cycles
    for L_cycle in range(L_cycles):  # 2 cycles
        z_L = L_transformer(z_L, z_H + input_embeddings)
    z_H = H_transformer(z_H, z_L)
```

#### 3. **Adaptive Computation Time (ACT)**
- Maximum 16 reasoning steps
- Q-learning based halting mechanism
- Two Q-heads predict halt vs continue values
- Exploration probability (10%) during training
- Always uses max steps during evaluation for batch consistency

### Model Configuration

```yaml
# Key architectural parameters
hidden_size: 512
num_heads: 8
expansion: 2.6666666666666665
H_cycles: 2
L_cycles: 2
H_layers: 4
L_layers: 4
halt_max_steps: 16
halt_exploration_prob: 0.1
pos_encodings: rope
rope_theta: 10000.0
```

### Key Files

1. **models/hrm/hrm_act_v1.py**: Core model implementation
   - `HierarchicalReasoningModel_ACTV1`: Main model class with ACT wrapper
   - `HierarchicalReasoningModel_ACTV1_Inner`: Inner model with H/L modules
   - Carry state management for recurrent processing

2. **models/layers.py**: Transformer building blocks
   - Custom `Attention` with FlashAttention support
   - `SwiGLU` activation function
   - `RotaryEmbedding` for positional encoding
   - RMS normalization

3. **models/sparse_embedding.py**: Puzzle-specific embeddings
   - Sparse embedding layer for puzzle identifiers
   - Custom SignSGD optimizer for sparse updates
   - Distributed training support

4. **models/losses.py**: Loss computation
   - Language modeling loss (cross-entropy)
   - Q-halt and Q-continue losses for ACT
   - Comprehensive accuracy metrics

5. **pretrain.py**: Training pipeline
   - Distributed training with PyTorch DDP
   - Cosine learning rate schedule with warmup
   - Weights & Biases integration
   - Checkpoint saving/loading

6. **evaluate.py**: Evaluation script
   - Loads checkpoints and evaluates on test sets
   - Saves model predictions for analysis

7. **puzzle_dataset.py**: Data handling
   - Memory-mapped dataset for efficiency
   - Supports multiple puzzle types (ARC, Sudoku, Maze)
   - Handles variable-length sequences with padding

## Training Details

### Optimization
- **Model Parameters**: AdamATan2 optimizer (improved Adam variant)
  - Learning rate: 1e-4 with cosine schedule
  - Weight decay: 0.01
  - Betas: (0.9, 0.95)
  
- **Puzzle Embeddings**: SignSGD optimizer
  - Learning rate: 1e-2 (higher for faster adaptation)
  - Weight decay: 0.01
  - Distributed all-reduce for gradient synchronization

### Training Strategy
1. **Batch Processing**: Global batch size 768
2. **Gradient Accumulation**: Supports multi-GPU training
3. **Mixed Precision**: Uses bfloat16 for efficiency
4. **Puzzle Grouping**: Batches examples from same puzzle together

### Loss Function
```python
total_loss = lm_loss + 0.1 * q_halt_loss + 0.01 * q_continue_loss
```

## Inference Process

1. **Initialize State**: Create empty carry state (z_H, z_L)
2. **Embed Inputs**: Token embeddings + puzzle embeddings + position embeddings
3. **Reasoning Loop**:
   - Reset carry state for new sequences
   - Execute H/L cycles with gradient on final step only
   - Predict tokens and halt decisions
   - Continue until halt signal or max steps
4. **Output**: Final token predictions after adaptive reasoning

## Novel Extension: Multi-Modal Hierarchical Reasoning Model (MM-HRM)

### Motivation
Current HRM excels at discrete puzzle solving but is limited to symbolic inputs. Many real-world reasoning tasks require integration of visual, textual, and structured data.

### Proposed Architecture: MM-HRM

#### 1. **Multi-Modal Input Processing**
- **Vision Branch**: Patch-based vision transformer encoder
- **Text Branch**: Existing token embeddings
- **Structure Branch**: Graph neural network for relational data
- **Cross-Modal Fusion**: Learned attention-based alignment

#### 2. **Hierarchical Multi-Modal Reasoning**
```python
# Extended architecture
class MultiModalHRM:
    def __init__(self):
        # Modal-specific encoders
        self.vision_encoder = VisionTransformer()
        self.text_encoder = TextEmbedding()
        self.structure_encoder = GraphNN()
        
        # Cross-modal fusion
        self.modal_fusion = CrossModalAttention()
        
        # Hierarchical reasoning (extended)
        self.H_level = HierarchicalModule(modal_aware=True)
        self.L_level = DetailedModule(modal_specific=True)
        
        # Modal-specific decoders
        self.vision_decoder = PixelDecoder()
        self.text_decoder = TokenDecoder()
        self.structure_decoder = GraphDecoder()
```

#### 3. **Modal-Aware ACT**
- Different halting thresholds per modality
- Modal importance weighting
- Asynchronous processing: some modalities may halt earlier

#### 4. **Applications**
- **Visual Reasoning**: Raven's matrices, visual puzzles
- **Multi-Modal QA**: Questions requiring image + text understanding
- **Scientific Discovery**: Combining equations, diagrams, and descriptions
- **Robotics Planning**: Visual scene + language instructions → action sequences

#### 5. **Training Enhancements**
- **Curriculum Learning**: Start with single modalities, gradually increase complexity
- **Modal Dropout**: Randomly drop modalities during training for robustness
- **Contrastive Alignment**: Ensure cross-modal representations are aligned

#### 6. **Expected Benefits**
- Handle more complex, real-world reasoning tasks
- Better generalization through multi-modal grounding
- Interpretable modal contributions to reasoning
- Efficient computation through modal-aware halting

### Implementation Roadmap
1. **Phase 1**: Add vision encoder for visual puzzle solving
2. **Phase 2**: Implement cross-modal attention mechanisms
3. **Phase 3**: Extend ACT for modal-aware computation
4. **Phase 4**: Benchmark on multi-modal reasoning datasets

This extension would position HRM as a general-purpose reasoning architecture capable of handling diverse real-world problems requiring integration of multiple information sources.

## Summary

HRM represents a significant advance in neural reasoning architectures through:
1. **Hierarchical Processing**: Separation of abstract and detailed reasoning
2. **Adaptive Computation**: Dynamic allocation of computational resources
3. **Recurrent Design**: Iterative refinement of reasoning
4. **Efficient Implementation**: Optimized for modern hardware with FlashAttention

The proposed MM-HRM extension would further enhance its capabilities, making it suitable for complex multi-modal reasoning tasks while maintaining the core benefits of hierarchical adaptive computation.