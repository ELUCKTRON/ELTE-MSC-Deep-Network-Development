# 06 - Backpropagation

> Summary of lecture 06 of Deep Network Development. Not official material.

## The problem
To train an MLP with gradient descent we need $\partial J / \partial \theta$ for *every* weight and bias. Written out, a two-layer network is a deeply nested expression, e.g. for one output

```math
\hat y = g_2\Big(\sum_k w^{(2)}_{k}\, g_1\big(\textstyle\sum_i w^{(1)}_{ki} x_i + b^{(1)}_k\big) + b^{(2)}\Big)
```

so each derivative is a derivative of a composite function.

## The chain rule
> **Rule (chain rule).** If $y = f(u)$ and $u = g(x)$, then $\dfrac{dy}{dx} = \dfrac{dy}{du} \cdot \dfrac{du}{dx}$. Introduce intermediate variables, differentiate each simple step, multiply.

> **Example (sigmoid derivative).** $\sigma(z) = (1 + e^{-z})^{-1}$. Let $u = 1 + e^{-z}$, so $\sigma = u^{-1}$. Then $\frac{d\sigma}{du} = -u^{-2}$ and $\frac{du}{dz} = -e^{-z}$, giving $\sigma'(z) = \frac{e^{-z}}{(1+e^{-z})^2} = \sigma(z)\big(1 - \sigma(z)\big)$.

When a variable feeds several later nodes (branching), the gradients arriving along each path are **summed**.

## Why "backpropagation"
The derivatives for different parameters share many factors: every weight in layer 1 needs the derivative of the loss with respect to the layer-2 output, and so on. Computing these again for each parameter wastes work.

> **Definition (backpropagation).** Gradient descent in which the derivatives are computed once per node, from the loss backwards towards the inputs, and the shared partial results are reused.

> **Definition (computational graph).** A graph whose nodes are elementary operations (add, multiply, square, sigmoid, ...) and whose edges pass intermediate values. It shows which values are needed to compute a given variable. We only need the derivative of each elementary operation; the derivative of the loss w.r.t. any variable is the product of local derivatives along the path (summed over paths).

| Node | Forward | Local derivative |
|---|---|---|
| add $c = a + b$ | sum | passes the gradient unchanged to both inputs |
| multiply $c = ab$ | product | gradient to $a$ is times $b$, to $b$ is times $a$ |
| square $c = a^2$ | $a^2$ | times $2a$ |
| sigmoid | $\sigma(a)$ | times $\sigma(a)(1-\sigma(a))$ |

## The algorithm
> **Method (backpropagation training loop).** (1) Derive the local derivatives symbolically. (2) Initialize the parameters, e.g. randomly. (3) Take one training example or a mini-batch. (4) **Forward pass:** plug in the data and current parameters and compute every node up to the loss. (5) **Backward pass:** starting from $\partial J/\partial J = 1$, multiply local derivatives backwards to get the gradient of each parameter. (6) Update $`\theta \leftarrow \theta - \alpha\, \partial J/\partial\theta`$. Go back to (3) until a fixed number of iterations is reached or early stopping triggers.

> **Example (one weight, one data point).** Model $\hat y = w x$, loss $J = (\hat y - y)^2$. Take $x = 2$, $y = 5$, $w = 1$, $\alpha = 0.05$.
> Forward: $\hat y = 2$, $e = \hat y - y = -3$, $J = 9$.
> Backward: $\partial J/\partial e = 2e = -6$; $\partial e/\partial \hat y = 1$; $\partial \hat y/\partial w = x = 2$; so $\partial J/\partial w = -12$.
> Update: $w = 1 - 0.05 \cdot (-12) = 1.6$. New $\hat y = 3.2$, $J = 3.24$ - the loss dropped.

Recomputing the loss after the update is a cheap sanity check that the step went downhill.

## PyTorch tensors
A `torch.tensor` behaves much like a NumPy array (`shape`, `dtype`, `ndim`, `numel()`, `stride()`), but in addition it:

- can live on different devices (CPU or GPU, `.device`);
- can be a node of a computational graph (`requires_grad`, `grad_fn`);
- gets its gradient filled into `.grad` by `torch.autograd` when `backward()` is called on the loss;
- supports lazy execution.

So in practice we only write the forward pass; PyTorch records the graph and runs backpropagation for us.

> **Pitfall.** Backpropagation does not change *what* is computed - it is the same gradient as differentiating by hand - only how efficiently it is computed.

## In one minute
- Training an MLP needs the gradient of the loss w.r.t. all weights and biases.
- The chain rule multiplies local derivatives; branches add their gradients.
- A computational graph breaks the network into elementary operations.
- Forward pass computes values; backward pass reuses them to compute all gradients at once.
- Loop: sample mini-batch, forward, backward, update, repeat.
- PyTorch autograd builds the graph from the forward code and fills `.grad`.
