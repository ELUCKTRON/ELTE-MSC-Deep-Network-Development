# 10 - Multi-class Classification and Model Selection

> Summary of exercise sheet 10 of Deep Network Development. Not official material.

## What the sheet is about
Everything needed to go from a binary classifier to a fair comparison of several multi-class networks: softmax and cross-entropy, scores per class, feature scaling, optimizers, regularisation and choosing a model. The exercise "Tiers and Optimizers" puts them together on customer data with four classes.

## Multi-class output and loss
The network ends with one raw score (logit) per class. Softmax turns the scores into probabilities, and cross-entropy punishes a low probability of the true class $c$:

$$p_j = \frac{e^{s_j}}{\sum_k e^{s_k}}, \qquad L = -\ln p_c$$

| | Shape | dtype |
|---|---|---|
| prediction (logits) | $(n, C)$ | float32 |
| target (class index $0 \dots C-1$) | $(n,)$ | int64 |

> **Example.** Logits $[2, 1, 0]$, true class 1. $e^2 + e^1 + e^0 = 7.39 + 2.72 + 1 = 11.11$, so $p = [0.67, 0.24, 0.09]$ and $L = -\ln 0.24 = 1.41$. The prediction is class 0, the largest logit.

> **Pitfall (double softmax).** `nn.CrossEntropyLoss` contains log-softmax. A softmax layer in the network raises no error, but the scores are squeezed twice, the loss stays too high and learning is slow.

> **Rule (first sanity check).** An untrained network with $C$ classes should start near loss $\ln C$: about 1.39 for 4 classes and 1.61 for 5. A very different start points to a mistake.

## Scores per class
Accuracy is one number and can hide a class that is never predicted. The confusion matrix has a row per true class and a column per predicted class.

```python
cm = np.zeros((C, C), dtype=int)
np.add.at(cm, (y_true, y_pred), 1)     # counts repeated pairs correctly
tp = np.diag(cm)
```

$$\text{precision} = \frac{TP}{TP + FP}, \qquad \text{recall} = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}$$

> **Example.** 20 samples; rows true, columns predicted:
>
> | | A | B | C |
> |---|---|---|---|
> | **A** | 12 | 2 | 0 |
> | **B** | 1 | 3 | 0 |
> | **C** | 1 | 1 | 0 |
>
> Accuracy is $15/20 = 0.75$. Class B: precision $3/6 = 0.5$, recall $3/4 = 0.75$, $F_1 = 0.6$. Class C is never predicted, so its recall is 0 and its precision would be $0/0$; report 0.

For rare classes, give their errors a larger weight in the loss (`weight=` in `CrossEntropyLoss`) or draw them more often.

## Feature scaling
The gradient of a weight is the average error times its input. An input in the tens of thousands therefore gets a gradient thousands of times bigger than an input near 1, and one learning rate cannot suit both.

> **Method (standardise).** 1. Fill missing values with the training median. 2. Compute mean and standard deviation of each column on the training rows only. 3. Apply $x' = (x - \mu)/\sigma$ with these same numbers to validation and test.

> **Pitfall.** Without scaling, plain gradient descent overshoots along the large feature. The loss does not fall; it jumps between a few high values.

## Optimizers
| Optimizer | Step | Remark |
|---|---|---|
| SGD | $\theta \leftarrow \theta - \eta g$ | slow along flat directions |
| Momentum | $b \leftarrow \mu b + g$, then $\theta \leftarrow \theta - \eta b$ | with a steady gradient up to $1/(1-\mu)$ times faster |
| Adam | running averages of $g$ and $g^2$, step $\approx \eta \cdot \hat m / \sqrt{\hat v}$ | step size hardly depends on the size of the gradient |

> **Example (momentum by hand).** $\mu = 0.5$, $\eta = 0.1$, constant gradient $g = 2$. The buffer is $2, 3, 3.5, 3.75, \dots$ and approaches $2/(1-0.5) = 4$. The step grows from 0.2 towards 0.4.

> **Note.** Adam softens bad scaling but does not replace it. A faster optimizer also reaches the overfitting phase earlier, so watch the validation loss.

## Regularisation
- **Weight decay** adds $\lambda\theta$ to the gradient; each step then multiplies a weight by $(1 - \eta\lambda)$ before the usual update. With Adam the added term is rescaled together with the gradient; `AdamW` shrinks the weights separately and behaves as expected.
- **Dropout** sets each activation to 0 with probability $p$ and divides the others by $1-p$, so the expected value stays the same. It is active after `model.train()` and off after `model.eval()`. A dropped unit passes no gradient in that step.

> **Example.** $\eta = 0.1$, $\lambda = 0.2$: every step keeps 98 % of the weight. A weight whose data gradient is 0 falls from 1 to $0.98^{100} \approx 0.13$ after 100 steps.

## Choosing a model
> **Method (grid search with early stopping).** 1. List the settings (depths, widths, learning rates); the number of runs is the product. 2. Train each one, keep the weights with the lowest validation loss, stop after `patience` epochs without a new minimum. 3. Compare the best validation losses. 4. Repeat the leading settings with other seeds. 5. Use the test set once, for the winner only.

> **Rule (is the gap real?).** If two seeds of one setting differ more than two settings do, the ranking is luck; take the smaller network. A test accuracy $p$ on $n$ samples has standard error $\sqrt{p(1-p)/n}$.

> **Example.** $p = 0.8$, $n = 400$: standard error $\sqrt{0.16/400} = 0.02$. A model with 0.81 is not clearly better.

## The four tasks of "Tiers and Optimizers"
1. **Scaling experiment.** Write logistic regression with gradient descent in NumPy and run it twice, on raw and on standardised columns. Record the loss before every update and compare the two curves. Steps: $z = Xw + b$, $p = \sigma(z)$, gradients $X^\top(p-y)/n$ and the mean of $p-y$.
2. **Four-class network.** Impute, standardise, one-hot encode the category column, train with `CrossEntropyLoss`, then predict the class of new customers. Column order and statistics must come from the training table.
3. **Report per class.** Compute precision, recall and $F_1$ from logged pairs of true and predicted labels, with 0 where a denominator is 0.
4. **Optimizer comparison.** Start one logistic regression from the same weights with SGD, momentum, Adam and SGD with weight decay; make the same number of full-batch steps; compare final losses and weight sizes. Expect weight decay to give smaller weights and a slightly higher training loss.

## Methods
- Logits + int64 targets + `CrossEntropyLoss`; `argmax(dim=1)` for the class.
- $\ln C$ as the expected starting loss.
- Confusion matrix with `np.add.at`; precision, recall and $F_1$ with safe division.
- Training statistics for imputing and standardising.
- SGD, momentum, Adam and AdamW update rules.
- Weight decay, dropout, early stopping with best weights restored.
- Grid search, several seeds, one use of the test set, standard error of an accuracy.
