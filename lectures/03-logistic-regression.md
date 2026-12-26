# 03 - Multivariate and Logistic Regression

> Summary of lecture 03 of Deep Network Development. Not official material.

## Recap: gradient descent for linear regression
Linear regression with MSE has a convex loss, so gradient descent with a small enough learning rate $\alpha$ finds the global optimum. Each step moves all parameters against the gradient: $`\theta_i \leftarrow \theta_i - \alpha\, \partial J / \partial \theta_i`$.

## Multivariate linear regression
One feature is rarely enough (a flat's price depends on area *and* distance to the centre). With $n$ input variables:

> **Formula (hypothesis).** $h_\theta(x) = \theta_0 + \theta_1 x_1 + \dots + \theta_n x_n$ - a hyperplane in $n+1$ dimensions ($n+1$ parameters).

> **Notation (vector form).** Add a dummy feature $x_0 = 1$. Then $h_\theta(x) = \theta^\top x$, and for the whole dataset (rows of $X$ are examples) $\hat y = X\theta$, in NumPy `X @ theta`.

> **Formula (gradient, matrix form).** $J(\theta) = \frac{1}{m}\lVert X\theta - y \rVert^2$, $\quad \nabla J = \frac{2}{m} X^\top (X\theta - y)$.

The loss is still quadratic and convex, so the guarantee of reaching the global minimum carries over.

## Feature scaling
If one feature ranges over $[20, 150]$ while $x_0 = 1$, the loss bowl becomes a long narrow valley. Gradient steps then zig-zag across it and convergence is very slow.

> **Formula (min-max scaling).** $x' = \dfrac{x - \min}{\max - \min} \in [0, 1]$.

> **Formula (standardization).** $x' = \dfrac{x - \mu}{\sigma}$ gives mean 0 and standard deviation 1.

> **Example.** Areas 50, 100, 150: min-max gives 0, 0.5, 1; standardization ($\mu = 100$, $\sigma \approx 40.8$) gives about $-1.22, 0, 1.22$.

> **Pitfall.** Scale each feature *separately*, with its own statistics. Min-max is more sensitive to outliers, since one extreme value squeezes all others together.

## Classification with regression?
Encoding classes as numbers (dog = 1, cat = 2, parrot = 3) and regressing implies nonsense like "average of dog and parrot = cat". Better: predict the **probability** that an example belongs to a class. For two classes, predict $P(\text{class } 1)$ and threshold at 0.5.

> **Definition (decision boundary).** The set of inputs where the model's output equals exactly 0.5. One feature: a point; two features: a line or curve in the plane; in general a surface.

> **Warning.** Plain linear regression on 0/1 labels is very sensitive to outliers: one far-away but correctly labelled point tilts the line and shifts the boundary, misclassifying points that were fine before.

## Logistic regression
> **Definition (sigmoid).** $\sigma(z) = \dfrac{1}{1 + e^{-z}}$, an S-shaped curve mapping any real number into $(0, 1)$, with $\sigma(0) = 0.5$.

> **Formula (hypothesis).** $h_\theta(x) = \sigma(\theta^\top x)$: a linear model squashed into a probability. Predict class 1 if $h_\theta(x) \ge 0.5$, i.e. if $\theta^\top x \ge 0$.

So the decision boundary is the hyperplane $\theta^\top x = 0$: a point for one feature, a line for two, an $(n-1)$-dimensional hyperplane for $n$ features.

> **Example.** $h(x) = \sigma(-6 + 3x)$. Boundary where $-6 + 3x = 0$, so $x = 2$. At $x = 3$: $\sigma(3) \approx 0.95$, class 1. At $x = 1$: $\sigma(-3) \approx 0.05$, class 0.

## The logistic loss
MSE with a sigmoid inside is not convex, so gradient descent could stall in a local minimum. Instead we use a loss that heavily penalizes confident wrong answers.

> **Formula (binary cross-entropy / log loss).** $$J(\theta) = -\frac{1}{m}\sum_{j}\Big[ y^{(j)} \log h_\theta(x^{(j)}) + (1 - y^{(j)}) \log\big(1 - h_\theta(x^{(j)})\big) \Big]$$ For $y = 1$ only the first term remains ($-\log h$, huge if $h \to 0$); for $y = 0$ only the second ($`-\log(1-h)`$).

> **Property.** With the sigmoid hypothesis this loss is convex, so gradient descent finds the global optimum.

> **Formula (gradient).** $\nabla J = \frac{1}{m} X^\top (h - y)$ with $h = \sigma(X\theta)$. It looks like the linear-regression gradient, but $h$ is now nonlinear.

> **Mistake.** "Logistic regression is a regression method." It outputs a continuous probability, but bounded in $(0,1)$; it is used for (binary) classification, not general regression.

## In one minute
- Multivariate linear regression: $\hat y = X\theta$ with a dummy $x_0 = 1$; still convex.
- Scale features (min-max or standardization), each on its own, or gradient descent crawls.
- For classes, predict probabilities; regression on class numbers is wrong.
- Logistic regression: $h = \sigma(\theta^\top x)$; boundary is the hyperplane $\theta^\top x = 0$.
- Use binary cross-entropy, not MSE: it is convex with the sigmoid.
- Gradient $\frac{1}{m} X^\top(h - y)$; threshold 0.5 for the final class.
