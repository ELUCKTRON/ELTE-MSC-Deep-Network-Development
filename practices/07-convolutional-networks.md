# 07 - A First Neural Network in PyTorch

> Summary of exercise sheet 07 of Deep Network Development. Not official material.

## What the sheet is about
The practice has two parts. The handout and its graded task introduce tensors, gradients and regression, from a straight line to a small network. The video notebook takes the passenger table from the previous week all the way to a trained binary classifier: load the CSV in two more ways, do minimal preprocessing, split the data, convert to tensors, define a small multilayer perceptron with `torch.nn`, and train it with a hand-written mini-batch loop. Preprocessing is kept deliberately crude this week; it is improved later.

## Loading the table: three options
1. Read the file as one string and split lines and commas yourself (fragile with quoted fields).
2. The `csv` module: `csv.reader` yields lists of strings; convert selected columns, map text categories through small dicts (e.g. `{"female": 0, "male": 1}`), and use `float("nan")` for empty fields.
3. pandas: `pd.read_csv(path)`, inspect with `.info()` / `.head()`, select columns and call `.to_numpy(dtype=np.float32)`; text columns become integer codes via `.astype("category").cat.codes` (missing values come back as $-1$ and must be reset to NaN).

> **Tip (column vector without copying).** `x[:, 0, None]` gives shape $(n, 1)$ through basic indexing, so it is a view; `x[:, [0]]` gives the same shape through advanced indexing, so it copies.

## Minimal preprocessing and splitting
- Replace NaN by 0 (`x[np.isnan(x)] = 0` or `np.nan_to_num`), a placeholder until proper imputation.
- Split into **disjoint** training, validation and test parts, here 60/20/20 by slicing at offsets $\lfloor 0.6n \rfloor$ and $\lfloor 0.8n \rfloor$.

> **Warning (unshuffled split).** Slicing in file order assumes the rows are already in random order. If they are not, the three parts can have different class distributions; shuffle (or stratify) before splitting.

> **Example.** $n = 500$ rows: training rows $0..299$, validation $300..399$, test $400..499$.

## Tensors versus arrays
`torch.Tensor` mirrors `ndarray`: indexing, slicing, masks, reductions with an axis, broadcasting. Differences worth remembering:

| NumPy | PyTorch |
|---|---|
| `a.size`, `a.strides` (bytes) | `t.numel()`, `t.stride()` (elements) |
| `a[::-1]` is a view | negative steps not allowed; `torch.flip` copies |
| - | `t.device`, `t.requires_grad`, `t.grad`, `t.grad_fn` |

> **Rule (conversion).** `torch.tensor(a)` copies the data; `torch.from_numpy(a)` and `t.numpy()` share memory, so a write on one side shows on the other. Inputs should be `float32`; binary labels also `float32` (0 or 1) for the BCE loss. NumPy floats are `float64` by default, and mixing the two types in a layer raises an error, so convert with `.float()`. Model and data must also be on the same device; go back with `.cpu()` before `.numpy()`.

## Gradients with autograd
A tensor created with `requires_grad=True` is a *leaf*. Every operation on it is recorded, and `backward()` on a **scalar** result walks the record in reverse, multiplies the local derivatives (chain rule) and writes the result into the leaf's `.grad`.

> **Example.** $f = (xy + z)^2$ at $x = 2$, $y = 3$, $z = -1$. With $s = xy + z = 5$: $f = 25$ and $\partial f/\partial s = 2s = 10$. So $\partial f/\partial x = 10y = 30$, $\partial f/\partial y = 10x = 20$, $\partial f/\partial z = 10$. After `f.backward()` these are `x.grad`, `y.grad` and `z.grad`.

> **Rule (three things to remember).** (1) If a value is used in several places, the gradients of all paths are added: $g = x^2 + 3x$ gives $2x + 3$. (2) `.grad` is added to, not replaced, so clear it before the next `backward()`. (3) Update parameters inside `torch.no_grad()`, otherwise the update itself is recorded.

## Regression: from a line to a network
The model is $\hat y = Xw + b$ with the mean squared error. One step of gradient descent is forward, loss, `backward()`, update, clear the gradients. The same step is available as `nn.Linear`, `nn.MSELoss` and `torch.optim.SGD`. With enough steps the line reaches the least-squares solution (the one from `np.polyfit`).

> **Example (one step).** Points $(0, 1)$ and $(1, 3)$, start $w = b = 0$. Errors $\hat y - y = [-1, -3]$, loss $(1 + 9)/2 = 5$. $\partial L/\partial w = \frac{2}{2}(-1 \cdot 0 - 3 \cdot 1) = -3$, $\partial L/\partial b = -4$. With learning rate $0.1$: $w = 0.3$, $b = 0.4$, and the loss falls to $2.825$.

- **Hidden layer:** `Linear(1, 16)`, ReLU, `Linear(16, 1)` adds up 16 hinges, so the prediction is a line with bends and can follow a curve. Without the activation, two linear layers are one linear layer: the loss stays exactly that of the straight line.
- **Parameters:** `nn.Linear(a, b)` stores a weight of shape $(b, a)$ and $b$ biases. The network above has $16 + 16 + 16 + 1 = 49$.
- **Real table:** standardise the features with the mean and standard deviation of the *training* rows, and divide a large target by a constant (here 1000) so the steps have a sensible size.
- **Judging it:** report RMSE and MAE in the unit of the target, next to a baseline that always predicts the training mean. On the customer register the line halves the baseline's RMSE, the hidden layer gains only about 1% more, but adding the one-hot plan as a feature helps clearly. A better feature can be worth more than a deeper model.

> **Pitfall ($(n, 1)$ against $`(n,)`$).** `nn.MSELoss` broadcasts these two shapes to $(n, n)$ and compares every prediction with every target. There is only a warning, and the model learns to predict the mean everywhere. Keep the target as $(n, 1)$.

## Defining the model
A network is a subclass of `nn.Module`: layers with parameters are created in `__init__`, and `forward(x)` computes the prediction. Calling `model(x)` runs `forward`.

```python
class TinyNet(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(n_in, 16), nn.ReLU(),
            nn.Linear(16, 1), nn.Sigmoid())
    def forward(self, x):          # x: (batch, n_in)
        return self.body(x)        # -> (batch, 1), a probability
```

- `nn.Sequential` is a list-like container that is itself a module, so its layers are registered and trained.
- A single `Linear(n_in, 1)` plus sigmoid is logistic regression; the MLP stacks hidden layers with ReLU in between.
- Consecutive `Linear` sizes must chain: `Linear(a, b)` must be followed by `Linear(b, c)`, otherwise the forward pass fails with a shape error.

> **Pitfall (plain Python list of layers).** Layers stored in an ordinary `list` attribute are not found by `model.parameters()`, so the optimizer never updates them. Use `nn.Sequential` (or `nn.ModuleList`).

## The training loop
> **Definition (binary cross-entropy).** For a predicted probability $\hat y$ and label $`y \in \{0,1\}`$: $\ell = -\big(y \log \hat y + (1-y)\log(1-\hat y)\big)$, averaged over the batch (`nn.BCELoss`). Accuracy rounds $\hat y$ and counts matches.

For each epoch:

1. `model.train()`; walk the training set in slices of `batch_size` (the last batch may be smaller).
2. Per batch: `optimizer.zero_grad()` (clear old `.grad`), `pred = model(xb)`, `loss = loss_fn(pred, yb[:, None])`, `loss.backward()` (backpropagation fills `.grad`), `optimizer.step()` (update, here Adam with learning rate $10^{-3}$).
3. `model.eval()`; run the validation batches inside `torch.no_grad()` (no graph is built) and record loss and accuracy.
4. Store epoch averages and plot training vs. validation curves.

After training, evaluate once on the test set.

> **Mistake (label shape).** The model outputs $(B, 1)$; labels sliced as $(B,)$ would broadcast against it into $(B, B)$ or raise. Add the axis: `yb[:, None]`.

> **Example (one BCE value).** $y = 1$, $\hat y = 0.8$: $\ell = -\log 0.8 \approx 0.223$. With $\hat y = 0.2$ the loss is $-\log 0.2 \approx 1.609$: confident mistakes cost much more.

The result (about 80% test accuracy) is hard to judge on its own, because the two classes are not equally frequent; the majority-class baseline must be compared, which is next week's improvement.

## Graded task - gradients and regression
- **(a) Autograd and a line:** partial derivatives of a small formula with `backward()` at several points (new leaves, or cleared gradients, for each point); then a fixed number of descent steps for a line that predicts churn from the standardised tenure, starting at zero.
- **(b) Line against MLP on a curve:** both trained on all rows for a fixed number of steps. The start weights are given and loaded with `load_state_dict`, so the results can be compared exactly.
- **(c) Predicting the spend:** keep only rows where all features are present, standardise, then report the RMSE of the mean baseline, the line and an MLP with 16 hidden units.

## Methods
- `requires_grad` and `backward()`; clear `.grad`, update under `no_grad`.
- Regression with `nn.Linear`, MSE and SGD; RMSE/MAE against the mean baseline; an MLP for curved data.
- CSV loading by hand, with `csv`, or with pandas, then conversion to `float32` arrays.
- NaN replacement and a 60/20/20 split by slicing.
- Array-to-tensor conversion (`torch.tensor` copy vs. `from_numpy` shared memory).
- Model definition via `nn.Module` + `nn.Sequential` (Linear, ReLU, Sigmoid).
- Mini-batch loop: `zero_grad`, forward, BCE loss, `backward`, `step`; validation under `no_grad`.
- Loss and accuracy curves, final test evaluation.
