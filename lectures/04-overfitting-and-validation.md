# 04 - Overfitting, Validation and the Artificial Neuron

> Summary of lecture 04 of Deep Network Development. Not official material.

## Closed-form least squares
Gradient descent needs many iterations and only approximates the optimum. For linear regression there is an exact shortcut: the MSE loss is a convex quadratic, so at its single minimum every partial derivative is zero. That gives $n+1$ linear equations in $n+1$ unknowns.

> **Formula (normal equation).** $`\theta^* = (X^\top X)^{-1} X^\top y = X^{+} y`$, where $X^{+}$ is the Moore-Penrose pseudoinverse (`np.linalg.pinv(X) @ y`).

> **Formula (regularized normal equation).** $`\theta^* = (X^\top X + \lambda I)^{-1} X^\top y`$. A small $\lambda > 0$ keeps the matrix invertible and the solution numerically stable.

The derivation is not part of the course; knowing and using the formula is.

## Logistic regression in code
A vectorized implementation needs only a few lines: `h = sigmoid(X @ theta)`, the loss is the mean binary cross-entropy (add a tiny `eps` inside the logs to avoid $\log 0$), and one step is `theta -= lr * X.T @ (h - y) / m`.

## Polynomial regression (not examined)
When the label is not a linear function of the features, add powers as new features: $h(x) = \theta_0 + \theta_1 x + \theta_2 x^2 + \dots + \theta_d x^d$. The parameters still appear linearly, so the loss stays quadratic in $\theta$ and the problem *is* linear regression on the expanded features $x, x^2, \dots$ (for one variable this gives a Vandermonde matrix). Powers differ hugely in scale, so scale each new feature separately.

## Train/test split and fitting regimes
> **Rule.** Train on a training set, measure on a disjoint test set that was never used for learning. The test score estimates performance on unseen data.

Watching both losses during training reveals three regimes:

| Regime | Training loss | Test loss | Meaning |
|---|---|---|---|
| Underfitting | high | high (similar) | model too simple; high bias |
| Just right | low | low | bias and variance balanced |
| Overfitting | very low | rising | model memorizes; high variance |

> **Example.** Ten noisy points can be hit exactly by a degree-9 polynomial: training error 0, but it swings wildly between the points and the test error is enormous. A degree-2 curve fits the trend instead.

In classification, an overly flexible model draws a contorted boundary around individual training points. Logistic regression has a linear boundary, so it rarely overfits unless the dataset is tiny. Deep networks with many parameters can memorize individual images, even by tiny compression artefacts.

## Remedies
- **Underfitting:** use a more expressive model (e.g. a convolutional network instead of linear regression for estimating age from photos).
- **Overfitting:**
  - a simpler model (fewer parameters);
  - more training data (usually expensive);
  - regularization;
  - early stopping.

> **Formula (L2 regularization).** $$J(\theta) = \frac{1}{m}\sum_j \big(h_\theta(x^{(j)}) - y^{(j)}\big)^2 + \lambda \sum_{i=1}^{n} \theta_i^2$$ Large weights tend to accompany overfitting, so we penalize them. The bias $\theta_0$ is not penalized. $\lambda = 0$ means no regularization; too large a $\lambda$ makes all-zero weights the cheapest solution.

> **Definition (early stopping).** Keep training while the held-out loss still improves (allowing some patience), then return the parameters from the best point.

> **Mistake.** Doing early stopping (or any tuning) on the *test* set. Choosing when to stop by test loss fits the model to the test set, so its score is no longer an honest estimate.

## Training, validation and test sets
Split the data three ways, e.g. 50 / 25 / 25 %. The validation set is used to choose **hyperparameters** - settings not learned by gradient descent: learning rate, polynomial degree or network architecture, number of iterations, $\lambda$, ...

> **Method (model selection).** (1) Pick a hyperparameter configuration $\psi$. (2) Train the parameters $\theta$ on the training set. (3) Score the trained model on the validation set and go back to (1). (4) Keep the configuration $`\psi^*`$ with the best validation score and its trained $`\theta^*`$. (5) Report the score of $`(\theta^*, \psi^*)`$ on the test set, once.

Hyperparameters usually have no usable gradient, so they are searched by hand, grid search, random search, Bayesian optimization or evolutionary methods. With little data, **cross-validation** rotates which part of the data serves as validation and averages the scores.

## The artificial neuron
A biological neuron sums weighted inputs on its dendrites and fires once its membrane potential crosses a threshold (details not examined). The artificial neuron (perceptron, 1958) is a discretized version:

> **Definition (artificial neuron).** $a = g\big(\sum_i w_i x_i + b\big) = g(w^\top x + b)$ with an activation function $g$. If $g$ is the sigmoid, a neuron is exactly multivariate logistic regression.

Differences from real neurons: sums instead of integrals over time; $g$ must be continuous and differentiable with a derivative that is not zero everywhere (a hard step would block gradient descent); weights may change sign. Neurons are the building blocks of the multilayer perceptron.

## In one minute
- Normal equation $`\theta^* = X^{+}y`$ solves least squares in one step; add $\lambda I$ for stability.
- Underfitting: both losses high. Overfitting: training loss low, test loss rising.
- Fix overfitting with simpler models, more data, L2 regularization, early stopping.
- Never tune on the test set; use a separate validation set for hyperparameters.
- Hyperparameters (learning rate, architecture, $\lambda$, epochs) are searched, not differentiated.
- A neuron = weighted sum + bias + activation; with a sigmoid it is logistic regression.
