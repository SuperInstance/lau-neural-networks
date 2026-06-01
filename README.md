# lau-neural-networks

A from-scratch neural network library in Rust: tensors, activations, loss functions, dense layers, backpropagation, optimizers (SGD, SGD+momentum, Adam), regularization (dropout, batch norm), weight initialization (Xavier, He), convolution (1D, 2D, pooling), and a neural decision agent.

Built on `nalgebra` for linear algebra, `serde` for serialization, and `rand` for stochastic operations. No framework dependencies — every layer of the network is implemented explicitly.

---

## What This Does

`lau-neural-networks` implements the full training loop of a feed-forward neural network from first principles:

- **Tensors** — 2D matrix type wrapping `nalgebra::DMatrix<f64>`, with arithmetic ops, matmul, broadcasting, reduction, and element-wise transforms.
- **Activations** — Sigmoid, Tanh, ReLU, LeakyReLU, Softmax, GELU, and Identity — each with a verified `derivative()` for backprop.
- **Loss functions** — MSE, Cross-Entropy, Binary Cross-Entropy, and Hinge loss — each with analytic gradients.
- **Layers** — `DenseLayer` (fully connected) with forward/backward, caching pre-activations for clean gradient computation.
- **Networks** — `FeedForward` chains layers sequentially; `BackpropEngine` runs forward → loss → reverse-mode backprop in one call.
- **Optimizers** — Vanilla SGD, SGD with momentum, and Adam (bias-corrected first/second moment estimates).
- **Regularization** — `Dropout` (inverted, training-mode only) and `BatchNorm1D` (learnable γ/β, running stats, full backward pass).
- **Initialization** — Xavier uniform, Xavier normal, and He/Kaiming normal.
- **Convolution** — `Conv1D` (per-channel 1D convolution with stride/padding), `Conv2D` (single-channel 2D convolution), and `Pool2D` (max or average).
- **Agent** — `NeuralAgent` wraps a policy network (ReLU hidden → Softmax output) that observes state tensors and selects actions; includes a `train_step` method using cross-entropy + Adam.

---

## Key Idea

This library is built for **understanding**, not just inference. Every operation — forward, backward, gradient computation, parameter update — is explicit and inspectable. You can grab weight gradients, peek at pre-activations, and verify the chain rule by hand. This makes it ideal for teaching neural network fundamentals, prototyping new architectures, or building RL agents from scratch.

---

## Install

```toml
[dependencies]
lau-neural-networks = "0.1"
```

Or clone and build:

```bash
git clone https://github.com/SuperInstance/lau-neural-networks.git
cd lau-neural-networks
cargo build
```

**Requirements:** Rust 2021 edition (≥ 1.56).

---

## Quick Start

### Train a network to fit y = 2x

```rust
use lau_neural_networks::*;

let w = Tensor::new(1, 1, vec![0.5]); // initial weight
let b = Tensor::new(1, 1, vec![0.0]);
let layer = DenseLayer::from_weights(w, b, Activation::Identity);
let mut net = FeedForward::new(vec![layer]);

let input = Tensor::new(1, 1, vec![1.0]);
let target = Tensor::new(1, 1, vec![2.0]);

let mut opt = optimizer::Adam::new(0.1);

for epoch in 0..200 {
    let (loss, wg, bg) = BackpropEngine::compute_gradients(
        &mut net, &input, &target, Loss::MSE,
    );
    opt.step(&mut net, &wg, &bg);
    if epoch % 50 == 0 {
        println!("epoch {} loss={:.6}", epoch, loss);
    }
}

let output = net.forward(&input, false);
println!("predicted: {:.4} (target: 2.0)", output.data[(0, 0)]);
```

### Multi-layer classification network

```rust
use lau_neural_networks::*;

let l1 = DenseLayer::new(4, 16, Activation::ReLU);
let l2 = DenseLayer::new(16, 8, Activation::ReLU);
let l3 = DenseLayer::new(8, 3, Activation::Softmax);
let mut net = FeedForward::new(vec![l1, l2, l3]);

let input = Tensor::new(1, 4, vec![0.5, -0.3, 0.8, 0.1]);
let target = Tensor::new(1, 3, vec![1.0, 0.0, 0.0]); // class 0

let (loss, wg, bg) = BackpropEngine::compute_gradients(
    &mut net, &input, &target, Loss::CrossEntropy,
);
println!("cross-entropy loss: {:.4}", loss);
```

### Neural agent for decision-making

```rust
use lau_neural_networks::*;

let mut agent = NeuralAgent::new(
    3,   // observation size
    8,   // hidden layer size
    vec!["left".into(), "right".into(), "forward".into()],
);

let obs = Tensor::new(1, 3, vec![0.1, 0.9, -0.2]);
let action = agent.act(&obs);
println!("agent chose: {}", agent.action_label(action));

// Train the agent to prefer action 0 for this observation
for _ in 0..50 {
    agent.train_step(&obs, 0, 0.01);
}

let probs = agent.action_probs(&obs);
println!("action probabilities: {:?}", probs);
```

### 2D convolution + pooling

```rust
use lau_neural_networks::conv::{Conv2D, Pool2D, PoolType};

let conv = Conv2D::new(3, 3, 1, 1); // 3×3 kernel, stride 1, pad 1
let input = Tensor::new(9, 1, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
let (oh, ow, feature_map) = conv.forward(&input, 3, 3);
println!("conv output: {}×{}", oh, ow);

let pool = Pool2D::new(2, 2, PoolType::Max);
let (ph, pw, pooled) = pool.forward(&feature_map, oh, ow);
println!("pooled: {}×{}", ph, pw);
```

---

## API Reference

### Tensor (`tensor`)

| Method | Description |
|--------|-------------|
| `Tensor::new(rows, cols, values)` | Create from flat row-major slice |
| `Tensor::zeros(rows, cols)` | Zero-initialized |
| `Tensor::ones(rows, cols)` | All-ones |
| `Tensor::from_element(rows, cols, val)` | Constant-filled |
| `.add(&other)`, `.sub(&other)` | Element-wise add/sub |
| `.mul_elem(&other)` | Element-wise multiply |
| `.scale(s)` | Scalar multiply |
| `.matmul(&other)` | Matrix multiplication |
| `.transpose()` | Transpose |
| `.broadcast(rows, cols)` | Broadcast (1,c) or (r,1) to (rows,cols) |
| `.map(f)` | Element-wise function |
| `.sum()`, `.mean()` | Reductions |
| `.row_sum()`, `.mean_axis(0)`, `.sum_axis(0)` | Axis-wise reductions |
| `.reshape(rows, cols)` | Reshape preserving data |
| `.as_slice()` | Flat Vec<f64> |
| `.shape()` | `(rows, cols)` |

### Activation (`activation`)

| Variant | Forward | Derivative |
|---------|---------|------------|
| `Sigmoid` | σ(x) = 1/(1+e⁻ˣ) | σ(x)(1−σ(x)) |
| `Tanh` | tanh(x) | 1 − tanh²(x) |
| `ReLU` | max(0, x) | step(x > 0) |
| `LeakyReLU(α)` | x if x > 0, else αx | 1 or α |
| `Softmax` | exp(xᵢ−max)/Σ | *(combined with CE loss)* |
| `GELU` | x·Φ(x) (tanh approx) | ½(1+tanh(√2·x)) + x·√2/2·sech²(√2·x) |
| `Identity` | x | 1 |

Use `.apply(&tensor)` for forward and `.derivative(&tensor)` for the Jacobian diagonal.

### Loss Functions (`loss`)

| Variant | Formula | Gradient |
|---------|---------|----------|
| `MSE` | mean((ŷ−y)²) | 2(ŷ−y)/n |
| `CrossEntropy` | −mean(y·log(ŷ)) | (ŷ−y)/batch |
| `BinaryCrossEntropy` | −mean(y·log(ŷ)+(1−y)·log(1−ŷ)) | (−y/ŷ+(1−y)/(1−ŷ))/n |
| `Hinge` | mean(max(0, 1−y·ŷ)) | −y/batch if margin > 0 |

### Layers (`layer`)

**`DenseLayer`** — Fully connected layer: `output = activation(input × W + b)`.

| Method | Description |
|--------|-------------|
| `DenseLayer::new(in, out, activation)` | Random init (He-like scaling) |
| `DenseLayer::from_weights(w, b, activation)` | Explicit weights |
| `.forward(&input, training)` | Forward pass, caches for backprop |
| `.backward(&grad_output)` | Computes weight/bias gradients, returns input gradient |
| `.weights()`, `.biases()`, `.weight_grad()`, `.bias_grad()` | Accessors |

**`FeedForward`** — Sequential network.

| Method | Description |
|--------|-------------|
| `FeedForward::new(layers)` | Create from DenseLayer list |
| `.forward(&input, training)` | Chain all layers |
| `.weights()` | Read-only access to all layer weights |

### Backpropagation (`backprop`)

**`BackpropEngine::compute_gradients(&mut net, &input, &target, loss_fn)`**

Returns `(loss_value, weight_grads, bias_grads)`. Runs forward pass, computes loss, then propagates gradients backward through all layers.

### Optimizers (`optimizer`)

All implement the `Optimizer` trait: `fn step(&mut self, net, weight_grads, bias_grads)`.

| Optimizer | Fields | Notes |
|-----------|--------|-------|
| `Sgd` | `lr` | Vanilla stochastic gradient descent |
| `SgdMomentum` | `lr`, `momentum` | Exponential moving average of gradients |
| `Adam` | `lr`, `beta1` (0.9), `beta2` (0.999), `epsilon` (1e-8) | Bias-corrected adaptive moments |

### Regularization (`regularize`)

**`Dropout`** — `Dropout::new(rate)`. During training, zeros elements with probability `rate` and scales survivors by `1/(1−rate)` (inverted dropout). During inference, passes through unchanged. `forward(&input, training)` and `backward(&grad_output)`.

**`BatchNorm1D`** — `BatchNorm1D::new(num_features)`. Normalizes each feature to zero mean and unit variance across the batch, then applies learnable scale (γ) and shift (β). Maintains exponential moving averages of mean/variance for inference. Full backward pass computes gradients for γ, β, and the input.

### Weight Initialization (`init`)

| Function | Distribution | Use Case |
|----------|-------------|----------|
| `xavier_init(fan_in, fan_out)` | U(−√(6/(fan_in+fan_out)), +…) | Sigmoid/Tanh activations |
| `xavier_normal_init(fan_in, fan_out)` | N(0, √(2/(fan_in+fan_out))) | Same, normal variant |
| `he_init(fan_in, fan_out)` | N(0, √(2/fan_in)) | ReLU/LeakyReLU activations |

### Convolution (`conv`)

| Type | Description |
|------|-------------|
| `Conv1D` | 1D convolution with configurable kernel size, stride, padding. Per-channel filtering. |
| `Conv2D` | 2D convolution on flattened (h×w, 1) tensors. Returns (out_h, out_w, Tensor). |
| `Pool2D` | 2D max or average pooling with configurable pool size and stride. |

### Agent (`agent`)

**`NeuralAgent`** — Policy network agent.

| Method | Description |
|--------|-------------|
| `NeuralAgent::new(obs_size, hidden_size, actions)` | Creates ReLU→Softmax policy net |
| `.act(&observation)` | Returns greedy action index |
| `.action_label(idx)` | Human-readable action name |
| `.action_probs(&observation)` | Full softmax probability vector |
| `.train_step(&obs, target_action, lr)` | Single cross-entropy + Adam update, returns loss |

---

## How It Works

### Forward Pass

Each `DenseLayer` computes `z = input × W + b` (matrix multiply + broadcast bias), then applies the activation function `a = σ(z)`. The pre-activation `z`, post-activation `a`, and input are cached for the backward pass.

### Backward Pass

Given `∂L/∂a` (the gradient of the loss w.r.t. the layer's output), each layer computes:

1. **Activation derivative:** `δ = ∂L/∂a ⊙ σ'(z)` — element-wise multiply by the activation's Jacobian diagonal.
2. **Weight gradient:** `∂L/∂W = inputᵀ × δ` — the outer product of input activations with the error signal.
3. **Bias gradient:** `∂L/∂b = Σ_batch δ` — sum over the batch dimension.
4. **Input gradient:** `∂L/∂x = δ × Wᵀ` — propagate the error to the previous layer.

The `BackpropEngine` chains these steps in reverse layer order.

### Adam Optimizer

Maintains exponential moving averages of gradients (first moment `m`) and squared gradients (second moment `v`):

```
m_t = β₁·m_{t-1} + (1−β₁)·g_t
v_t = β₂·v_{t-1} + (1−β₂)·g_t²
m̂_t = m_t / (1−β₁ᵗ)    (bias correction)
v̂_t = v_t / (1−β₂ᵗ)
θ_t = θ_{t-1} − lr · m̂_t / (√v̂_t + ε)
```

### Batch Normalization

Normalizes each feature across the batch: `x̂ = (x − μ_batch) / √(σ²_batch + ε)`, then applies learnable affine transform: `y = γ · x̂ + β`. During training, updates running statistics via exponential moving average. The backward pass computes gradients for γ, β, and the input using the chain rule through the normalization.

### Dropout (Inverted)

During training, each element is multiplied by a Bernoulli mask (keep probability = 1 − rate), then scaled by `1/(1−rate)` so that expected activations match inference values. During inference, the input passes through unchanged.

---

## The Math

### Backpropagation (Chain Rule)

For a network with layers `f₁, f₂, …, f_L` and loss `ℓ`:

$$\frac{\partial \ell}{\partial W_k} = \frac{\partial \ell}{\partial a_L} \cdot \prod_{i=L}^{k+1} \frac{\partial f_i}{\partial a_{i-1}} \cdot \frac{\partial f_k}{\partial W_k}$$

Each layer computes its local Jacobian and propagates the chain backward.

### Cross-Entropy + Softmax

When the output layer uses softmax and the loss is cross-entropy, the gradient simplifies beautifully:

$$\frac{\partial \mathcal{L}}{\partial z_i} = p_i - y_i$$

where $p_i = \text{softmax}(z)_i$ and $y_i$ is the one-hot target. This is why `CrossEntropy::gradient` returns `predicted - target`.

### GELU Activation

$$\text{GELU}(x) = x \cdot \Phi(x) \approx \frac{x}{2}\left(1 + \tanh\left(\sqrt{2/\pi}\left(x + 0.044715x^3\right)\right)\right)$$

This library uses the simpler tanh approximation: $\text{GELU}(x) = \frac{x}{2}(1 + \tanh(\sqrt{2} \cdot x))$.

### Xavier Initialization

For a layer with `fan_in` inputs and `fan_out` outputs:

$$W \sim U\left(-\sqrt{\frac{6}{\text{fan\_in} + \text{fan\_out}}}, \sqrt{\frac{6}{\text{fan\_in} + \text{fan\_out}}}\right)$$

Preserves activation variance across layers for sigmoid/tanh networks.

### He Initialization

For ReLU networks:

$$W \sim \mathcal{N}\left(0, \sqrt{\frac{2}{\text{fan\_in}}}\right)$$

Accounts for the fact that ReLU zeros half the activations, doubling the required variance.

---

## Tests

58 inline unit tests across all modules:

```bash
cargo test
```

Tests cover: activation values and derivatives, loss computation and gradients, layer forward/backward shapes and values, optimizer convergence (SGD, momentum, Adam), dropout behavior (zeros during training, pass-through during inference), batch normalization (zero-mean output, backward shape), initialization variance, convolution output shapes and known-value checks, and agent training convergence.

---

## License

MIT
