A minimal, educational implementation of a modern transformer language model—featuring Grouped-Query Attention (GQA), rotary positional embeddings, RMSNorm/QK-Norm, a hybrid Muon/AdamW optimizer, and SwiGLU activations. Designed to be clear and easy to modify, this codebase is ideal for students, researchers, and engineers interested in understanding or prototyping contemporary LLM methods.

Table of Contents
Project Overview

Key Features

Architecture Details

Installation

Usage

Training

Inference

API and Code Structure

Dataset

Results and Metrics

References

Troubleshooting & FAQ

License

Project Overview
This repository implements a compact transformer language model that incorporates multiple recent innovations in LLM design and training:

Grouped-Query Attention (GQA), based on Qwen3 and Qwen2, for memory and compute efficiency.

Rotary Positional Embeddings (RoPE) for improved extrapolation to long context windows.

QK-Norm & RMSNorm for training stability.

Hybrid Optimization with Muon for 2D matrices and AdamW for other parameters.

SwiGLU activation and residual connections in feedforward layers.

Goal: To help users learn and experiment with the latest trends in LLM design using transparent, well-commented code.

Key Features
Grouped-Query Attention (GQA): Reduces compute/memory using fewer key-value heads, supports larger models with less hardware.

Rotary Positional Embeddings: Improves the model's ability to generalize to longer texts.

QK-Norm/RMSNorm: Stabilizes attention and normalization, eases deep network training.

Muon Optimizer: Orthogonalizing optimizer (Newton-Schulz) for matrix parameters, boosting convergence.

SwiGLU Activation: Modern feedforward nonlinearity for better expressive power.

Efficient Data Pipeline: Uses HuggingFace datasets and tokenizers for scalable, reproducible training.

Automatic Mixed Precision (AMP): Faster training with less memory, included by default.

Cosine LR Scheduling & Gradient Accumulation: Modern training tricks for stable convergence.

Rich Metrics: Tracks loss, accuracy, perplexity, and saves best/final checkpoints.

Architecture Details
Component	Specification/Notes
Layers	6 (can scale up easily)
Hidden Size	384
Attention Heads	8
Key/Value Heads	4 (Grouped-Query Attention)
Feedforward Dim	1536
Activation	SwiGLU
Normalization	RMSNorm (with QK-Norm for Q/K in attention)
Positional	Rotary Positional Embeddings
Optimizer	Muon (matrices), AdamW (others)
Gradient Tricks	Accumulation, AMP
Dropout	0.1 (configurable)
Tie Weights	Output projection tied to token embeddings
Parameters	~32M
Batch Size	24
Seq Length	512
Steps/Epochs	2000 steps (~12 minutes demo, adjust as needed)
Installation
Prerequisites
Python 3.9+ (recommended)

PyTorch (CUDA strongly recommended)

transformers

datasets

tqdm

numpy

Setup
bash
pip install torch transformers datasets tqdm numpy
No other dependencies are required. Model is designed to run in Colab or any local machine with a CUDA GPU.

Usage
Training
Configure Parameters
All parameters are located in the ModelConfig dataclass. Adjust model size, steps, and optimizer settings there.

Prepare Dataset
Uses HuggingFace's HuggingFaceTB/smollm-corpus (Cosmopedia-v2). Automatically downloads, tokenizes, and caches up to 500,000 tokens.

Run Training
In notebook or script:

python
# Train model
python minimalqwen_gpt_muon.py
# Model, metrics, and checkpoints will be saved to disk automatically.
Training prints device info, config, progress bar, metrics, and saves best/final weights.

Checkpoints
Models are checkpointed to best_model.pt and final_model.pt. You can resume or evaluate at any stage.

Inference
Load Model

python
from minimalqwen_gpt_muon import TextGenerator
generator = TextGenerator(model_path='final_model.pt')
Generate Text

python
outputs = generator.generate("The future of AI is", max_length=100)
print(outputs)
Supports temperature, nucleus/top-k sampling, stop tokens, and batch generations.

Interactive Mode
Run the interactive CLI to generate text and test model behavior:

text
python minimalqwen_gpt_muon.py  # and follow prompt for interactive mode
API and Code Structure
Main Sections:

ModelConfig: All architectural/training knobs documented and adjustable.

MinimalLLM: Modular model class, easy to swap backends, heads, activations.

Qwen3Attention: Implements GQA, QK-Norm, RoPE.

Muon Optimizer: Custom optimizer based on Newton-Schulz orthogonalization, for matrix parameters.

Data Pipeline: Tokenization, caching, streaming, batching.

Trainer: Steps, logging, checkpointing, validation.

Inference: Independent text generator class, supports sampling/greedy modes.

See inline comments for learning, or modify components for experiments.

Dataset
Corpus: HuggingFaceTB/smollm-corpus (Cosmopedia-v2).

Documents: 2,000 (default for fast demonstration/training).

Tokens: 500,000 (can scale to millions, edit ModelConfig accordingly).

Sequence length: 512 (can change for longer context).

No API key required.
If prompted for HF_TOKEN just click cancel.

Results and Metrics
Example training run with defaults (12 mins on Colab T4 15GB GPU):

Step	Validation Loss	Validation Accuracy	Validation Perplexity
2000	1.12	0.751	3.05
You can monitor validation and training curves via stdout progress. Checkpoints are automatically saved when validation loss improves.

References
Qwen3 Grouped-Query Attention

Rotary Positional Embeddings

Muon Optimizer

Karpathy: GPT From Scratch

SwiGLU Paper

Cosine LR Scheduler

Troubleshooting & FAQ
CUDA not detected: Make sure PyTorch is installed with CUDA and Colab/your system has GPU enabled.

Dataset download failures: Try reconnecting, check HuggingFace API status.

OOM issues: Lower batch size, reduce model size, increase gradient accumulation steps.

Sluggish training: Use AMP, decrease model size, or run on better hardware.

Custom datasets: Replace loading section, ensure streaming/tokenization compatibility.

License
This code is offered for educational and research purposes only, with all original pretrained weights and datasets sourced from public open datasets. For commercial use, please ensure compliance with upstream dataset and dependency licenses.

Acknowledgements
Citations and strong influences from open AI and ML communities.
Videos and blog posts referenced in comments and documentation.
Core design merges Qwen3, Muon, and transformer best-practices for clarity and modularity.
