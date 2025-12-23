# Mamba Implementation Plan for nanoGPT

## Objective
Replace the `CausalSelfAttention` mechanism in nanoGPT with the Mamba architecture (State Space Models).

## Background
Mamba is a structured state space model (SSM) that offers linear scaling with sequence length, unlike the quadratic scaling of standard Transformers. It achieves this by using a selective scan mechanism.

## Implementation Details

### 1. Configuration Updates (`GPTConfig`)
We need to add Mamba-specific hyperparameters to the `GPTConfig` class in `model.py`:
- `d_state`: SSM state dimension (default: 16)
- `d_conv`: Local convolution width (default: 4)
- `expand`: Block expansion factor (default: 2)

### 2. Mamba Layer Implementation
Since we want to keep "nanoGPT" minimal and dependency-free (besides PyTorch), we will implement a **Pure PyTorch** version of the Mamba layer. This involves:
- **Input Projections**: Projecting input to `x` (hidden), `z` (gate), `B`, `C`, `dt` (params).
- **1D Convolution**: A depthwise causal 1D convolution.
- **Selective Scan**: The core recurrence, implemented in PyTorch.
    - $h_t = \bar{A} h_{t-1} + \bar{B} x_t$
    - $y_t = C h_t$
    - Where $\bar{A}, \bar{B}$ are discretized parameters dependent on input (selection).
- **Output Projection**: Projecting back to embedding dimension.

### 3. Integration Strategy
The user requested replacing `CausalSelfAttention`.
- **Option A (Strict Replacement)**: Replace `CausalSelfAttention` class with `Mamba` class inside the existing `Block`. The `MLP` remains.
- **Option B (Mamba Block)**: Define a `MambaBlock` that follows standard Mamba architecture (Mamba layer serves as both mixer and MLP-like expansion), potentially removing the separate MLP.

**Plan**: We will proceed with **Option A** initially to respect the "replace CausalSelfAttention" request literally, but providing flexibility to remove the MLP if desired. We will construct a `Mamba` nn.Module that mimics the `CausalSelfAttention` interface (taking `x`).

### 4. Code Structure
The `model.py` file will be updated.
- New class `Mamba(nn.Module)`
- Updates to `GPTConfig`
- Updates to `Block` (switch logic or replacement) or `GPT` class to use `Mamba` instead of `CSA`.

## Verification
- We will verify that the model constructs and runs a forward pass.
- We will checking if loss decreases on a dummy training run.
