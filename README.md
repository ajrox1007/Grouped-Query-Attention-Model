Access to Notebook: https://colab.research.google.com/drive/1dDtepH4ZtjfaORmtEYNo0P6dOdl8bsbx?usp=sharing
# GroupQueryAttentionModel - Qwen3-Style Transformer Implementation

## 🔍 Overview

This repository contains a complete implementation of a small-scale transformer language model featuring **Grouped-Query Attention (GQA)**, inspired by modern architectures like Qwen3. The implementation includes training code with the innovative **Muon optimizer**, comprehensive data preprocessing, and an interactive inference system.

## ✨ Key Features

### Architecture Highlights
- **Grouped-Query Attention (GQA)**: Efficient attention mechanism reducing memory usage while maintaining performance
- **Rotary Position Embedding (RoPE)**: Advanced positional encoding for better sequence understanding
- **SwiGLU Feed-Forward Networks**: State-of-the-art activation function for improved model capacity
- **RMS Normalization**: Stable normalization technique used in modern LLMs
- **QK-Normalization**: Enhanced attention stability through query-key normalization

### Training Infrastructure
- **Muon Optimizer**: Revolutionary momentum-based optimizer with Newton-Schulz orthogonalization
- **Mixed Precision Training**: Automatic mixed precision (AMP) support for efficient GPU utilization
- **Gradient Accumulation**: Flexible batch size management for memory-constrained environments
- **Learning Rate Scheduling**: Cosine annealing with warmup for optimal convergence

### Data & Tokenization
- **SmolLM Corpus Integration**: Uses HuggingFace's Cosmopedia-v2 dataset
- **Intelligent Caching**: Automatic data preprocessing and caching system
- **Token Management**: Efficient tokenization with configurable sequence lengths

## 📊 Model Specifications

| Component | Configuration |
|-----------|--------------|
| **Architecture** | 384d, 6L, 8H, 1536ff |
| **Parameters** | ~32.15M total parameters |
| **Attention Heads** | 8 query heads, 4 key-value heads |
| **Sequence Length** | 512 tokens |
| **Vocabulary** | 49,152 tokens (SmolLM tokenizer) |
| **Training Data** | 500K tokens from Cosmopedia-v2 |

## 🚀 Quick Start

### Prerequisites
```bash
pip install torch torchvision torchaudio
pip install transformers datasets tqdm
pip install numpy matplotlib
```

### Training the Model
```python
# Simply run the main training cell
python GroupQueryAttentionModel.ipynb
```

The training will:
1. 📦 Load and cache the dataset automatically
2. 🏗️ Initialize the model with Qwen3-inspired architecture
3. 🔥 Train for 2000 steps with Muon optimizer
4. 💾 Save checkpoints at regular intervals
5. 📈 Display real-time metrics (loss, accuracy, perplexity)

### Interactive Text Generation
```python
# Load the inference system
generator = TextGenerator("final_model.pt")

# Generate text
generated_text = generator.generate(
    prompt="What is artificial intelligence?",
    max_length=100,
    temperature=0.8,
    top_p=0.9
)
```

## 🏗️ Architecture Deep Dive

### Grouped-Query Attention (GQA)
```python
class Qwen3Attention(nn.Module):
    def __init__(self, config: ModelConfig):
        # 8 query heads, 4 key-value heads
        self.n_heads = 8
        self.n_kv_heads = 4
        self.n_kv_groups = 2  # 8//4 = 2 queries per key-value pair
```

**Benefits:**
- 🔸 **Memory Efficiency**: Reduces KV cache size by 50%
- 🔸 **Speed**: Faster attention computation
- 🔸 **Scalability**: Better performance on longer sequences

### Muon Optimizer Innovation
The implementation features the cutting-edge **Muon optimizer**, which:
- 🔄 Uses Newton-Schulz iterations for momentum orthogonalization
- ⚡ Provides faster convergence than traditional optimizers
- 🎯 Automatically adapts learning rates based on parameter shapes
- 💪 Combines with AdamW for non-2D parameters

### Advanced Components

#### Rotary Position Embedding (RoPE)
```python
class Rotary(nn.Module):
    # Encodes positional information directly into attention weights
    # Better extrapolation to longer sequences than learned embeddings
```

#### SwiGLU Activation
```python
class SwiGLUFeedForward(nn.Module):
    # activation = SiLU(gate_proj(x)) * up_proj(x)
    # More expressive than ReLU-based networks
```

## 📈 Training Results

The model achieves impressive results on the validation set:

| Metric | Value |
|--------|--------|
| **Final Loss** | 1.1095 |
| **Accuracy** | 75.30% |
| **Perplexity** | 3.03 |
| **Training Time** | ~2.5 minutes (A100 GPU) |

### Training Progress
- 📊 **Step 500**: Validation Loss 4.995, Accuracy 23.29%
- 📊 **Step 1000**: Validation Loss 3.181, Accuracy 40.79% 
- 📊 **Step 1500**: Validation Loss 1.904, Accuracy 60.59%
- 📊 **Final**: Validation Loss 1.110, Accuracy 75.30%

## 🔧 Configuration Options

### Model Architecture
```python
@dataclass
class ModelConfig:
    d_model: int = 384          # Hidden dimension
    n_heads: int = 8            # Number of attention heads
    n_kv_heads: int = 4         # Number of key-value heads (GQA)
    n_layers: int = 6           # Number of transformer layers
    d_ff: int = 1536           # Feed-forward dimension
    max_seq_len: int = 512      # Maximum sequence length
```

### Training Parameters
```python
# Optimizer settings
muon_lr: float = 0.01          # Muon learning rate
weight_decay: float = 0.1      # L2 regularization
dropout: float = 0.1           # Dropout probability

# Training schedule  
max_steps: int = 2000          # Total training steps
batch_size: int = 24           # Batch size
gradient_accumulation_steps: int = 4
```

## 📁 File Structure

```
GroupQueryAttentionModel.ipynb
├── Training Implementation
│   ├── Model Architecture (MinimalLLM)
│   ├── Attention Mechanism (Qwen3Attention)
│   ├── Feed-Forward Networks (SwiGLUFeedForward)
│   ├── Optimization (Muon + AdamW)
│   └── Training Loop
├── Inference System
│   ├── Text Generation (TextGenerator)
│   ├── Interactive Mode
│   └── Perplexity Calculation
└── Utilities
    ├── Data Loading & Caching
    ├── Tokenization
    └── Evaluation Metrics
```

## 🎛️ Interactive Features

### Text Generation Modes
- **Sampling Mode**: Creative text generation with temperature control
- **Greedy Mode**: Deterministic output selection
- **Nucleus Sampling**: Top-p filtering for quality control
- **Top-k Sampling**: Limited vocabulary sampling

### Generation Parameters
```python
generator.generate(
    prompt="Your prompt here",
    max_length=100,           # Maximum tokens to generate
    temperature=0.8,          # Sampling randomness (0.1-2.0)
    top_p=0.9,               # Nucleus sampling threshold
    top_k=50,                # Top-k sampling limit
    do_sample=True,          # Enable sampling vs greedy
    num_return_sequences=1    # Number of outputs
)
```

## 🔬 Technical Implementation Details

### Memory Optimization
- **Automatic Mixed Precision**: FP16 training for 2x speedup
- **Gradient Checkpointing**: Available for memory-constrained training
- **Efficient Caching**: Preprocessed data caching to avoid recomputation
- **KV Cache Optimization**: GQA reduces memory usage significantly

### Numerical Stability
- **RMS Normalization**: More stable than LayerNorm
- **QK Normalization**: Prevents attention score overflow
- **Gradient Clipping**: Prevents exploding gradients
- **Newton-Schulz Iterations**: Numerically stable orthogonalization

## 📚 Research Background

This implementation incorporates several cutting-edge techniques:

1. **Grouped-Query Attention**: Introduced in PaLM and adopted by models like Llama-2, Code Llama
2. **Muon Optimizer**: Revolutionary optimization technique for transformer training
3. **RoPE**: Rotary Position Embedding from RoFormer, used in GPT-NeoX, LLaMA
4. **SwiGLU**: Swish-Gated Linear Units from PaLM, shown to improve performance
5. **RMS Norm**: Root Mean Square normalization from T5, more stable than LayerNorm

## 🛠️ Customization Guide

### Scaling the Model
```python
# For larger models, adjust:
config = ModelConfig(
    d_model=768,        # Increase hidden size
    n_heads=12,         # More attention heads  
    n_kv_heads=6,       # Maintain 2:1 ratio for GQA
    n_layers=12,        # Deeper architecture
    d_ff=3072          # Scale feed-forward proportionally
)
```

### Dataset Modification
```python
# Use different datasets:
dataset = load_dataset("your_dataset_name", split="train")
# The tokenization pipeline will automatically adapt
```

## 🏆 Performance Benchmarks

### GPU Requirements
- **Minimum**: 8GB GPU memory (RTX 3080, V100)
- **Recommended**: 16GB+ (RTX 4090, A100)
- **Training Time**: ~2-3 minutes per 2000 steps on A100

### Scaling Characteristics
- **Linear scaling** with sequence length up to 512 tokens
- **Sublinear memory growth** thanks to GQA
- **Efficient inference** with KV caching optimization

## 🤝 Contributing

This implementation serves as an educational and research platform. Areas for enhancement:

- 🔸 **Multi-GPU Training**: Distributed training support
- 🔸 **Longer Sequences**: Extension to 2K+ token sequences  
- 🔸 **More Datasets**: Integration with additional corpora
- 🔸 **Evaluation Suite**: Comprehensive benchmarking tools
- 🔸 **Model Variants**: Different size configurations

## 📜 License & Citation

This implementation is provided for educational and research purposes. If you use this code in your research, please cite the relevant papers for the techniques implemented:

```bibtex
@article{muon2024,
  title={Muon: Momentum Orthogonalized by Newton-schulz},
  author={...},
  year={2024}
}

@article{gqa2023,
  title={GQA: Training Generalized Multi-Query Transformer Models},
  author={Ainslie et al.},
  year={2023}
}
```

## 🚨 Notes & Limitations

- **Training Data**: Limited to 500K tokens for demonstration
- **Model Size**: Intentionally small for educational purposes
- **Evaluation**: Basic perplexity evaluation included
- **Production Use**: Additional safety and alignment measures needed

---

**Built with ❤️ for the AI research community**

*For questions, issues, or contributions, please refer to the notebook documentation and inline comments.*
