# 05 - The Multilayer Perceptron

> Summary of lecture 05 of Deep Network Development. Not official material.

## Tools: NumPy vs. PyTorch
NumPy runs array code on the CPU. PyTorch offers the same array programming plus GPU support, computational graphs and automatic differentiation. Logistic regression in PyTorch shrinks to a `nn.Linear` layer, a sigmoid and `nn.BCELoss`.

## What one neuron can and cannot do
A sigmoid neuron is logistic regression, so its decision boundary is a single hyperplane (a line for two inputs). Many datasets need more: e.g. in the Iris flower data the middle species sits *between* the other two, so no single line separates it.

> **Idea.** Combine several linear boundaries: feed the outputs of first-layer neurons into a second neuron that acts like a logical AND or OR of the regions.

> **Example (AND with one neuron).** For inputs $`x_1, x_2 \in \{0,1\}`$, take $h = \sigma(20x_1 + 20x_2 - 30)$. Only $(1,1)$ gives a positive argument ($+10$, so $h \approx 1$); the others give $-30$ or $-10$ ($h \approx 0$). Changing the bias to $-10$ yields OR.

> **Rule (linear separability).** One neuron can only realize linearly separable functions. XOR (1 when exactly one input is 1) is not linearly separable, so a single neuron cannot learn it; two layers can (e.g. XOR = (x1 OR x2) AND NOT (x1 AND x2)).

> **Theorem (universal approximation).** A two-layer network with sigmoid activations and enough hidden neurons can approximate any continuous function arbitrarily well. It says nothing about how to *find* those weights efficiently.

## Architecture
> **Definition (MLP).** A stack of fully connected (dense) layers: every neuron in a layer receives every output of the previous layer (`torch.nn.Linear`). The input and output "layers" contain no neurons or weights; they just hold data.

> **Notation.** Layer $k$ has weight matrix $W_k \in \mathbb{R}^{S_k \times S_{k-1}}$ and bias vector $b_k \in \mathbb{R}^{S_k}$, where $S_k$ is the number of neurons in layer $k$ and $S_0$ the number of inputs. $\Theta$ denotes all weights and biases together.

> **Formula (two-layer MLP).**
>
> ```math
> \hat y = h_\Theta(x) = g_2\big(W_2\, g_1(W_1 x + b_1) + b_2\big)
> ```
>

> **Example (parameter count).** 3 inputs, 4 hidden neurons, 1 output: $W_1$ is $4 \times 3$, $b_1$ has 4 entries, $W_2$ is $1 \times 4$, $b_2$ has 1, so $12 + 4 + 4 + 1 = 21$ parameters.

## Activation functions
> **Warning.** Without a nonlinearity between layers the network collapses: $W_2(W_1 x + b_1) + b_2$ is again a single linear map, no stronger than linear regression. Hidden layers *always* need an activation.

| Name | Formula | Range |
|---|---|---|
| sigmoid | $1/(1+e^{-z})$ | $(0, 1)$ |
| tanh | $\tanh z$ | $(-1, 1)$ |
| ReLU | $\max(0, z)$ | $[0, \infty)$ |

ReLU is cheap and almost always works well for hidden layers. The *last* activation depends on the task:

| Task | Last activation $g_2$ | Loss |
|---|---|---|
| regression | none (identity) | MSE |
| binary classification | sigmoid | binary cross-entropy |
| multi-class classification | softmax | cross-entropy |

A sigmoid at the output would cap regression predictions at 1, useless for estimating e.g. age.

## Training: (stochastic) gradient descent
The loss is a function of all parameters $\Theta$; gradients are computed automatically by PyTorch (the mechanism, backpropagation, is next lecture).

- **Batch gradient descent:** average the loss over the full training set for every step - accurate but very expensive.
- **Stochastic gradient descent (SGD):** compute each step on a small random *mini-batch*. Smaller batches give noisier steps (higher variance); larger batches cost more memory and compute.

> **Tip.** In practice the mini-batch is as large as GPU memory allows. With small batches, lower the learning rate so training still converges. Popular SGD variants: momentum, AdaGrad, RMSprop, Adam (`torch.optim`).

Trained MLPs learn curved decision boundaries by themselves; deeper and wider networks fit more complex shapes but also overfit more easily on noisy data.

## Vector labels
Labels can be vectors too, e.g. predicting cholesterol *and* blood sugar.

- **Regression:** no final activation; MSE averaged over examples and over the label components.
- **Multi-class classification:** one output per class, turned into probabilities.

> **Definition (softmax).** $`\mathrm{softmax}(z)_i = \dfrac{e^{z_i}}{\sum_k e^{z_k}}`$. Outputs are positive and sum to 1, so they form a probability distribution over the classes.

> **Example.** $z = (2, 1, 0)$: $e^z \approx (7.39, 2.72, 1)$, sum $11.11$, softmax $\approx (0.67, 0.24, 0.09)$.

> **Formula (cross-entropy).** With a one-hot target $y$ (1 at the true class, 0 elsewhere): $J = -\sum_{i=1}^{K} y_i \log \hat y_i = -\log \hat y_{\text{true}}$. For $K = 2$ it reduces to binary cross-entropy.

**MNIST** is the classic test: $28 \times 28$ grey digit images (784 inputs), 10 classes, 60k training and 10k test images; an MLP with a softmax output handles it well.

## In one minute
- One neuron = one linear boundary; XOR needs a hidden layer.
- MLP: dense layers $W_k, b_k$; two layers can approximate any function in principle.
- Hidden layers need a nonlinearity (ReLU by default), or the network is just linear.
- Output: identity + MSE (regression), sigmoid + BCE (binary), softmax + CE (multi-class).
- SGD trains on random mini-batches; Adam and friends are common variants.
- One-hot targets with cross-entropy for multi-class problems like MNIST.
