# Story Understanding AI – From Scratch

An educational Artificial Intelligence project focused on
building, training, and evaluating a story understanding
model from scratch using Python, PyTorch, and CUDA.

## Project Overview

The goal is to develop a small language model capable of
reading short stories and answering questions about their
content.

The model will be initialized with random weights and
trained on a custom dataset without relying on pretrained
language models or external AI APIs.

## Project Objectives

- Understand neural network fundamentals.
- Create a custom training dataset.
- Build and train a custom tokenizer.
- Implement a Transformer-based architecture.
- Train the model using GPU acceleration.
- Evaluate the model on previously unseen stories.
- Analyze model errors and generalization capabilities.
- Develop an interactive application.

## Target Capabilities

- Character identification
- Location identification
- Event extraction
- Question answering
- Basic story summarization
- Classification of simple moral lessons

## Technology Stack

- Python 3.12
- PyTorch 2.9.1
- CUDA 12.8
- NumPy
- Git and GitHub

## Development Environment

| Component | Specification |
|---|---|
| Operating System | Windows 11 |
| Python | 3.12.10 |
| PyTorch | 2.9.1+cu128 |
| GPU | NVIDIA GeForce RTX 2080 |
| VRAM | 8 GB |
| CUDA Runtime | 12.8 |
| Compute Capability | 7.5 |

## Installation

Create a Python virtual environment:

```powershell
py -3.12 -m venv .venv
```

Install PyTorch with CUDA support:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

Install project dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Verify the development environment:

```powershell
.\.venv\Scripts\python.exe scripts/check_environment.py
```

## Development Roadmap

- [x] Development environment configuration
- [x] PyTorch and CUDA installation
- [x] GPU detection and environment verification
- [ ] GPU computation test
- [ ] Tensor fundamentals
- [ ] Neural network fundamentals
- [ ] Dataset creation
- [ ] Custom tokenizer
- [ ] Transformer implementation
- [ ] Model training
- [ ] Model evaluation
- [ ] Graphical user interface

## Project Status

Under development.

## Author

Marco Torquati