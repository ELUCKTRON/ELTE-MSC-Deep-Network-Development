# 08 - Deep CNNs, Unstable Gradients and Transfer Learning

> Summary of lecture 08 of Deep Network Development. Not official material.

## CNNs in PyTorch
A model is an `nn.Module`: layers are created in `__init__`, and `forward` computes the output from a batch. For LeNet-5 on $32 \times 32$ grey images the shapes evolve as

| Step | Output shape |
|---|---|
| input | (bs, 1, 32, 32) |
| `Conv2d(1, 6, 5)` + ReLU | (bs, 6, 28, 28) |
| `MaxPool2d(2)` | (bs, 6, 14, 14) |
| `Conv2d(6, 16, 5)` + ReLU + pool | (bs, 16, 5, 5) |
| flatten | (bs, 400) |
| `Linear` 400 -> 120 -> 84 -> classes | (bs, 10) |

The final activation and loss are chosen by task, as for MLPs.

> **Definition (padding and stride).** *Padding* adds a border (usually zeros) around the input so the output can keep the input size (`padding="same"`). *Stride* is the step between filter positions; stride 2 roughly halves the output resolution. Pooling layers can use strides too.

> **Formula (output size).** For input size $n$, kernel $k$, padding $p$, stride $s$: $`\;n_{\text{out}} = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1`$. Example: $n = 32, k = 5, p = 0, s = 1$ gives 28.

## What a CNN learns
Visualizing feature maps of a network trained on ImageNet shows a hierarchy: first-layer filters respond to edges, colour transitions and corners; middle layers to textures and parts; last layers to whole concepts (faces, printed text, cat vs. dog cues). Searching for inputs that maximize a given filter confirms this: deeper filters prefer increasingly complex patterns.

## ImageNet and very deep networks
Deep CNNs (AlexNet 2012 onwards) brought a sharp drop in ImageNet error. VGG-19 (2014): 19 weight layers, about 143M parameters, weeks of multi-GPU training - and notoriously hard to train from scratch. The reason is how gradients scale through many layers.

## The unstable gradient problem
Take one neuron per layer, $`a = g(w\,a_{\text{prev}})`$. Backpropagating through it multiplies the gradient by $`g'(\cdot)\, w`$. Through $L$ layers the gradient at the front is a product of $L$ such factors.

> **Rule (vanishing / exploding gradients).** If the factors $`|g'\, w|`$ are typically below 1, their product shrinks exponentially with depth (*vanishing gradient*): early layers barely learn. If typically above 1, it grows exponentially (*exploding gradient*): early layers take huge steps and do not converge. In general a long product of random factors is rarely near 1, so different parts of a deep net learn at wildly different speeds.

> **Example.** $\sigma'(z) = \sigma(z)(1-\sigma(z)) \le 0.25$. Ten sigmoid layers with $w = 1$ scale the gradient by at most $0.25^{10} \approx 10^{-6}$. At $z = 5$, $\sigma'(5) \approx 0.0066$, about 38 times smaller than at $z = 0$.

**Activation choices:** sigmoid and tanh saturate (derivative near 0 for large $|z|$), so they are avoided inside deep nets. ReLU has derivative 1 for positive inputs. Its flaw: a neuron that receives only negative inputs outputs 0 everywhere and stops learning ("dead ReLU"). Leaky ReLU, $\max(0.01z, z)$, keeps a small slope for $z < 0$; in practice plain ReLU usually suffices.

## Fix 1: batch normalization
Multiplying a value by a constant in the forward pass multiplies its gradient by the same constant in the backward pass, so rescaling activations also rescales gradients.

> **Formula (batch normalization).** For each feature $x_i$, using the mean $\mu_i$ and standard deviation $\sigma_i$ over the recent batch(es):
>
> ```math
> \hat x_i = \frac{x_i - \mu_i}{\sigma_i + \epsilon}, \qquad y_i = w_i\,\hat x_i + b_i
> ```
>
> The learned $w_i, b_i$ let the network choose a different scale and shift than 0 / 1 if that helps.

Inserted every few layers, it keeps activation and gradient magnitudes similar throughout the network.

## Fix 2: residual connections
> **Definition (residual block).** The block adds its input to its output: $y = F(x) + x$, where $F$ is a few conv/BN/ReLU layers.

> **Property.** $\frac{\partial y}{\partial x} = F'(x) + 1$: the "+1" path carries the gradient backwards unchanged (a gradient highway), even if $F'$ is tiny.

A second view: with $F \approx 0$ the block is the identity, so a deep ResNet can learn a long chain of small refinements. Ordinary layers with activations find it hard to represent the identity. ResNets (2015) trained networks with hundreds of layers and beat human top-5 accuracy on ImageNet. Modern efficient designs (e.g. MobileNet v2) combine batch norm and residual blocks; keeping gradients well scaled is a central concern of deep learning.

## Transfer learning
> **Definition.** Reusing knowledge learned on one task to solve another.

Problem: classify cats vs. dogs with 500 photos each. A deep network trained from scratch overfits; a small network underfits. Solution, *pretrain then fine-tune*:

1. Find a large dataset somewhat similar to the target (e.g. ImageNet, 1000 classes) - or simply download a network already pretrained on it.
2. Train (or take) a deep network on that dataset.
3. Remove its last layers (the old classifier head).
4. Attach new layers that fit the target task (e.g. one sigmoid output).
5. Fine-tune on the small target dataset.

Pretraining needs millions of parameters, 100k+ examples and long training; fine-tuning only trains a few thousand new parameters and needs a few hundred or thousand examples.

> **Definition (weight freezing).** Mark some or all pretrained parameters as not trainable (`param.requires_grad = False`) before fine-tuning. Fewer trainable parameters means less overfitting.

> **Rule (rules of thumb).** Little target data: train only a few layers. Target task far from the pretraining one: keep only the early pretrained layers, since later layers are more task-specific.

## In one minute
- Padding keeps size, stride downsamples; $n_{\text{out}} = \lfloor (n + 2p - k)/s \rfloor + 1$.
- CNN layers learn a hierarchy: edges, then parts, then objects.
- Backprop multiplies by $`g'\,w`$ per layer, so deep nets suffer vanishing/exploding gradients.
- Prefer ReLU; sigmoid/tanh saturate.
- Batch norm rescales activations; residual blocks $F(x) + x$ give a gradient highway.
- Transfer learning: pretrain on big data, replace the head, fine-tune, optionally freeze weights.
