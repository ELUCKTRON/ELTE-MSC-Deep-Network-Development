# 09 - Autograd, Regularisation and Choosing the Loss in PyTorch

> Summary of exercise sheet 09 of Deep Network Development. Not official material.

## What the sheet is about
The practice has a video notebook with slides, and a handout with a graded task on binary classification of the customer register. The video has four themes: why `np.vectorize` is not real vectorisation; how computational graphs and automatic differentiation work in PyTorch (compared with the older static-graph style); two regularisation tools, dropout and input noise, plus early stopping; and how the task (regression, binary, multi-class) fixes the last layer, the loss, the label shapes and the metrics.

## `np.vectorize` and friends
`np.vectorize(f)` makes a scalar Python function accept arrays (with broadcasting), but internally it still loops in Python, so it is as slow as the loop. The same holds for `np.apply_along_axis`, `np.frompyfunc`, `np.piecewise`. Prefer a real array expression whenever one exists; use these only for convenience, for inherently sequential logic, or for external functions you cannot rewrite.

> **Example.** `f(a, b) = a - b if a > b else a + b` vectorised properly is `np.where(a > b, a - b, a + b)`: same result, no Python loop.

## Computational graphs
> **Definition (static vs. dynamic graph).** In the older static style the code first *declares* a graph (placeholders, variables, operations) and evaluates it later in a session: optimisable, but hard to debug. PyTorch is **eager**: every operation computes immediately, like NumPy, and a graph is recorded on the fly only when some input has `requires_grad=True`.

- `torch.autograd.grad(out, [p1, p2])` returns the partial derivatives; `out.backward()` instead **adds** them into each leaf's `.grad`.
- During the forward pass intermediate values needed for derivatives are saved (e.g. the input of `abs`, since its derivative is its sign); the backward pass frees them. A second backward over the same graph fails unless `retain_graph=True`, or request all gradients in one call.
- Gradients accumulate across `backward` calls (useful for several losses on a shared network), which is why the training loop calls `optimizer.zero_grad()`.
- The graph is rebuilt in every forward pass; `torch.compile` can turn code into an optimised static graph.

> **Example (one gradient step by hand).** Model $\hat y = wx + b$, squared error $L = (y - \hat y)^2$, with $w = 1$, $b = 0$, $x = 3$, $y = 5$. Forward: $\hat y = 3$, $L = 4$. Backward: $\partial L/\partial w = -2(y - \hat y)x = -12$, $\partial L/\partial b = -2(y - \hat y) = -4$. With learning rate $0.1$: $w \leftarrow 2.2$, $b \leftarrow 0.4$, and the new prediction $7.0$ overshoots (the step was large).

```python
w = torch.tensor([1.], requires_grad=True)
b = torch.tensor([0.], requires_grad=True)
loss = (5. - (w * 3. + b)) ** 2
loss.backward()                 # w.grad = -12, b.grad = -4
with torch.no_grad():
    w -= 0.1 * w.grad; b -= 0.1 * b.grad
```

> **Definition (`nn.Parameter`).** A tensor subclass with `requires_grad=True` by default, which an `nn.Module` registers automatically when assigned as an attribute, so it appears in `model.parameters()` and reaches the optimizer.

> **Rule (leaving the graph).** `t.detach()` gives a tensor sharing the values but without graph history; `with torch.no_grad():` (or the decorator form) builds no graph at all, used for validation and metrics; `torch.inference_mode()` is a leaner variant. Store `loss.detach()` (or `loss.item()`) in loss histories, otherwise each stored loss keeps its graph alive.

## Fighting overfitting
- **Input or hidden noise:** add Gaussian noise during training only, e.g. `if self.training: h = h + sigma * torch.randn_like(h)`.
- **Dropout:** `nn.Dropout(p)` zeroes each hidden activation with probability $p$ during training (and rescales the rest); it has no parameters. `model.train()` / `model.eval()` switch it on and off.
- **Early stopping:** track validation loss each epoch; on a new minimum, save a copy of the model (`copy.deepcopy`); stop when no improvement has occurred for `patience` epochs; restore the best copy before testing.

> **Note.** With dropout the reported training loss is noisier and higher than the network's true training loss, and training may need more epochs.

> **Example (patience).** Patience 3, validation losses $0.50, 0.45, 0.47, 0.46, 0.48, 0.49$: the best is at epoch 2; epochs 3-5 bring no new minimum, so training stops after epoch 5 and the epoch-2 weights are restored.

## Matching task, last layer, loss and shapes
| Task | Last layer | Loss | Prediction / target |
|---|---|---|---|
| regression, $k$ outputs | `Linear(·, k)`, no activation | `nn.MSELoss` | float $(B, k)$ / float $(B, k)$ |
| binary | `Linear(·, 1)` + `Sigmoid` | `nn.BCELoss` | prob. $(B, 1)$ / float 0-1 $(B, 1)$ |
| multi-class, $k \ge 3$ | `Linear(·, k)`, no activation | `nn.CrossEntropyLoss` | logits $(B, k)$ / int64 indices $(B,)$ |

> **Warning (no softmax before CrossEntropyLoss).** `CrossEntropyLoss` applies log-softmax itself, so the model must output raw logits. Likewise `BCEWithLogitsLoss` expects no sigmoid; switching between the two binary losses changes several lines.

- The `Dataset.__getitem__` return shapes decide the batch shapes: a tensor of shape $s$ becomes $(B,) + s$, a Python scalar becomes $(B,)$. So return `y[i, None]` for BCE targets and a plain integer for cross-entropy targets.
- Metrics: accuracy for classification only (never for regression); with imbalance use balanced accuracy (macro-averaged recall), macro precision and the confusion matrix. From logits, `argmax` gives the class directly; softmax is only needed for probabilities, since it does not change the order.

> **Example (logits).** Logits $[1.0, 3.0, 0.0]$: argmax is class 1. Softmax gives about $[0.11, 0.84, 0.04]$, the same winner.

## Binary classification from start to end
**Input matrix.** On the training rows: fill gaps with the median, standardise the numeric columns, one-hot encode the categories in a fixed order, and join everything. Here $4 + 6 + 4 + 3 = 17$ columns. The training medians, means and deviations are saved and reused unchanged for every later file.

**Class balance.** Either drop rows of the larger class until both are equal (undersampling), repeat rows of the smaller one (oversampling), or keep all rows and pass `pos_weight` $= n_{\text{neg}} / n_{\text{pos}}$ to the loss. Always compare with the baseline, the share of the larger class.

> **Rule (logits are safer than probabilities).** Leave the sigmoid out of the network and use `nn.BCEWithLogitsLoss`. It computes $\ell = \max(0, -z) + (1 - y)z + \ln(1 + e^{-|z|})$ from the logit $z$, which neither overflows nor takes the logarithm of 0. Its gradient is simply $\partial \ell / \partial z = \sigma(z) - y$. With sigmoid plus `BCELoss`, a very wrong prediction saturates in `float32` and its gradient vanishes, just where it is needed most.

> **Example.** $z = 2$, $y = 0$: $\ell = 0 + 2 + \ln(1 + e^{-2}) \approx 2.127$, the same as $-\ln(1 - \sigma(2))$. The gradient is $\sigma(2) - 0 \approx 0.881$.

**Training.** Each epoch draws a new order with `torch.randperm(n)` and walks through it in batches: `zero_grad`, forward and loss, `backward`, `step`. The output $(B, 1)$ is squeezed to $(B,)$ to match the labels. The network 17-32-16-1 has 1121 parameters, logistic regression 18.

> **Tip (loss before training).** An untrained classifier with $K$ balanced classes should start near $\ln K$: $0.693$ for two, $1.386$ for four. A much larger value usually means that the inputs were not scaled.

**Evaluation.** The class is 1 if $\sigma(z) > 0.5$, which is the same as $z > 0$. On the register, logistic regression and the MLP score about the same (0.66), so the hidden layers bring nothing measurable. A difference must also be larger than the random error of the test set, about $\sqrt{p(1-p)/n}$.

> **Example (random error).** Accuracy $0.8$ on $n = 400$ rows: $\sqrt{0.8 \cdot 0.2 / 400} = 0.02$. Two models at $0.80$ and $0.81$ cannot be told apart.

> **Mistake (keeping the best weights).** `model.state_dict()` returns references, so the "saved" weights keep changing during training. Use `copy.deepcopy(model.state_dict())`. To store a model, `torch.save` the state dict, later `load_state_dict` into the same class and call `eval()`.

## Graded task - a first network
- **(a)** Fit the preprocessing on the training file and report its numbers.
- **(b)** Train the 17-32-16-1 network with Adam in mini-batches for a fixed number of epochs and predict the classes of a test file.
- **(c)** Predict a second test file with the same model, without retraining and with the statistics of the *training* file.

## Methods
- Preprocessing fitted once on training rows; class balance by sampling or `pos_weight`.
- `BCEWithLogitsLoss` on raw logits; check the first loss against $\ln K$; compare with the baseline and logistic regression.
- Replace `np.vectorize` by genuine array expressions (`np.where`, ufuncs).
- `requires_grad`, `autograd.grad` vs. `backward()`, `retain_graph`, gradient accumulation and `zero_grad`.
- Manual gradient-descent step and custom `nn.Parameter` models.
- `detach`, `no_grad`, `inference_mode` for evaluation and loss logging.
- Dropout, additive Gaussian noise (training mode only), early stopping with patience and best-model restore.
- Choosing output layer, loss, target dtype and shape, and metrics per task.
