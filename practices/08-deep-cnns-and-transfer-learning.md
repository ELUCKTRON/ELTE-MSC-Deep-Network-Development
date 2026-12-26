# 08 - Preprocessing a Table and Mini-batch Iteration

> Summary of exercise sheet 08 of Deep Network Development. Not official material.

## What the sheet is about
The practice has a video notebook with slides, and a worksheet on transfer learning, regularisation and evaluation. The video continues the passenger classifier from week 7 in two directions: (1) the preprocessing steps that week 7 skipped, each discussed with its trade-offs, and (2) three ways to feed mini-batches to the training loop: slicing, a hand-written iterator or generator, and PyTorch's `Dataset` / `DataLoader`. The notebook implements only the minimal preprocessing again and leaves the rest as practice.

## Preprocessing steps
### 1. Missing values
Networks cannot handle NaN (or $\pm\infty$): one such value poisons every computation it touches. Options:

- fill with zero (simple, but zero may be a real value);
- fill with a chosen value: mean, median, or a deliberate constant;
- for a categorical variable, a separate "missing" category;
- fill **and** add a 0/1 flag column per affected variable;
- drop rows or columns with gaps (loses data).

> **Rule (training vs. using a trained model).** When training, a flag column (or a "missing" category, which becomes the same thing after one-hot) lets the model learn what a gap means. A finished MLP has a fixed input layout, so at inference time you can only fill values; then pick a *typical* in-distribution value (e.g. the median or a middle sorted value), since out-of-distribution inputs give unpredictable outputs.

> **Example (mean is not always typical).** A 0/1 variable with 60% ones has mean 0.6, a value the network never saw. The middle sorted value (here 1) is at least a value from training.

Implementation tools: `np.isnan` masks; `nan*` reductions; `np.where(mask, col_means, x)` with the means broadcast per column; `mask.astype(np.float32)` as the flag column; `np.mean(x, where=valid)` to ignore arbitrary entries.

### 2. Categorical variables
Categories have no order, so integer codes are misleading; convert multi-level categories to **one-hot** (e.g. port of embarkation with 3 levels). A two-level variable is already a single 0/1 column.

### 3. Shuffling
Files are often sorted by something (date, origin). Splitting an ordered file gives parts with different distributions. Shuffle all arrays with **one shared permutation**:

```python
rng = np.random.default_rng(7)        # seeded, reproducible
perm = rng.permutation(len(X))
X, y = X[perm], y[perm]
```

`np.random.shuffle` shuffles one array in place along axis 0; a separate shuffle of `X` and `y` would break the pairing.

### 4. Label distribution and balancing
The loss averages over examples, so a frequent class dominates it and an underfitting model drifts towards always predicting that class. Whether to balance depends on whether deployment data has the same imbalance.

- **Resampling:** drop majority or duplicate minority examples before training, or (better) keep the data and draw balanced mini-batches (`rng.choice` / `rng.integers` per class).
- **Weighted loss:** compute per-example losses with `reduction="none"`, multiply by class weights, then average.
- Use metrics that account for imbalance, not plain accuracy alone.

> **Example (class weights).** 80 examples of class A and 20 of class B: weights $1$ for A and $4$ for B give both classes the same total weight, $80 \cdot 1 = 20 \cdot 4$.

### 5. Splitting
Training / validation / test by proportions (here 60/20/20) or by fixed counts, after shuffling.

### 6. Feature scaling
With inputs on very different scales (one in $[20, 150]$, the bias input constant 1), the loss surface becomes a long narrow valley where gradient descent zig-zags. Scale each variable **independently**:

> **Formula (min-max).** $x' = \dfrac{x - x_{\min}}{x_{\max} - x_{\min}} \in [0, 1]$ (sensitive to outliers).

> **Formula (standardisation).** $x' = \dfrac{x - \mu}{\sigma}$, giving mean 0 and standard deviation 1.

Statistics come from the training split only. The order of steps is a design decision per dataset.

## Regression with several labels
For a label vector $\mathbf y$ the output layer has one unit per label with identity activation, and the MSE averages over examples and over the label components:

$$L = \frac{1}{N}\sum_{n=1}^{N} \frac{1}{K}\sum_{k=1}^{K} \big(\hat y_{nk} - y_{nk}\big)^2$$

If the labels live on different scales, either scale the labels like features or weight the components (again via `reduction="none"`).

## Three ways to iterate over mini-batches
1. **Slicing in the loop:** `for i in range(0, n, B): xb = X[i:i+B]; yb = y[i:i+B, None]`.
2. **Custom iterator or generator:** a class with `__iter__` returning `self` and `__next__` slicing the next batch and raising `StopIteration` at the end (usable for exactly one pass); or, shorter, a generator function that `yield`s `(xb, yb)` pairs. The training loop becomes `for xb, yb in batches(X, y, B):`.
3. **`Dataset` + `DataLoader`:** subclass `torch.utils.data.Dataset` with `__len__` and `__getitem__(i)` returning one example, e.g. `(x[i], y[i, None])` of shapes $(d,)$ and $(1,)$. `DataLoader(ds, batch_size=32, shuffle=True)` stacks examples into $(B, d)$ and $(B, 1)$ and reshuffles every epoch; use `shuffle=False` for evaluation.

> **Note (iterable vs. iterator again).** A `DataLoader` is an *iterable*: each `for` loop over it gets a fresh iterator, so the same object serves every epoch. The hand-written iterator class is used up after one pass and must be recreated per epoch.

> **Example (batch count).** 534 training rows, batch size 32: $\lceil 534/32 \rceil = 17$ batches, the last with $534 - 16 \cdot 32 = 22$ rows. Averaging the per-batch losses therefore slightly overweights that last batch.

## Worksheet - faults on steel plates
The data has 27 numeric features per plate and a fault type as class. A network with layers 27-16-8-3 is already trained on three of the classes. The exercises extend it to six classes and compare training choices.

**Before training.** Split with stratification, so that each part has the same class shares, and fit the scaler on the training rows only.

- **Full batch against mini-batches:** one update per epoch, or one per batch from `DataLoader(TensorDataset(X, y), ...)`. Mini-batches give more, noisier updates per epoch. Compute the validation loss on the whole validation set, stop early, and restore the best weights (`copy.deepcopy(model.state_dict())`).
- **Transfer learning:** build the six-class network, copy the hidden layers of the three-class one into it, and add a new output layer. Freeze the copied layers with `requires_grad = False` and give the optimizer only the trainable parameters. Compare with the same network trained from scratch: with few labelled rows the copied features can help, but if the new classes need other features, freezing holds the model back.
- **Unequal classes:** `WeightedRandomSampler` draws rare classes more often, with row weights $1/n_{\text{class}}$. Use it for the training loader only; validation and test keep their real distribution.

> **Definition (scores for unequal classes).** *Accuracy* is the share of correct rows. *Balanced accuracy* is the mean of the recalls of all classes. *Macro-F1* is the mean of the F1 scores of all classes. The last two count a rare class as much as a frequent one; the confusion matrix shows which classes are mixed up.

> **Example.** 90 plates of class A, 10 of class B, and a model that always says A. Accuracy is $0.90$, balanced accuracy $(1 + 0)/2 = 0.50$.

> **Formula (L1 and L2 penalty).** $L = L_{\text{CE}} + \lambda \sum |w|$ or $L = L_{\text{CE}} + \lambda \sum w^2$, summed over weights but not biases, and added before `backward()`. L1 pushes many weights close to zero (a sparse network); L2 makes all weights smaller but rarely zero.

> **Example.** Weights $[3, -0.1]$: the L2 gradients $2w$ are $[6, -0.2]$, so the small weight is hardly pushed. The L1 gradients are $[1, -1]$: both are pushed equally hard, and the small one soon reaches zero.

> **Warning (reading the results).** Choose $\lambda$, the sampler and the epochs on the validation set, and use the test set once. One split is not enough to say that a method is better in general. Large weights in the first layer are not a proof that a feature is important either, because later layers can cancel them.

## Methods
- Missing values: fill (zero, mean, median, constant), flag columns, extra category, or drop; `np.where` with broadcast column statistics.
- One-hot encoding for multi-level categories.
- Shared random permutation with a seeded `default_rng`.
- Balancing via resampling, balanced batches, or weighted per-example loss (`reduction="none"`).
- Min-max scaling or standardisation per feature, fitted on training data.
- Multi-output regression with averaged MSE.
- Mini-batches by slicing, iterator class, generator, or `Dataset`/`DataLoader`.
- Transfer learning: copy layers, freeze them, train a new head; compare with training from scratch.
- `WeightedRandomSampler`, balanced accuracy and macro-F1 for unequal classes; L1/L2 penalties on the weights.
