# 02 - Linear Regression

> Summary of lecture 02 of Deep Network Development. Not official material.

## The setting
Regression = supervised learning with a continuous label. With one input variable each example is a point $(x, y)$ in the plane, and we look for a curve through the cloud of points. The simplest choice is a straight line.

> **Formula (hypothesis, first version).** $h_\theta(x) = \theta x$ - a line through the origin whose slope is the single parameter $\theta$.

## Mean squared error
> **Definition (MSE loss).** For $m$ training examples $$J(\theta) = \frac{1}{m} \sum_{j=1}^{m} \left( h_\theta(x^{(j)}) - y^{(j)} \right)^2$$ Squaring makes every error positive and punishes large errors much more than small ones. Minimizing this is the *least squares* method.

In $J$ the data $x, y$ are fixed constants; only $\theta$ varies. So $J$ is a function of the parameters, and for a linear hypothesis it is a quadratic: a parabola for one parameter.

## How to find the minimum
- **Grid search:** evaluate $J$ at a fixed set of values per parameter and keep the best combination. With $n$ parameters and $k$ values each we need $k^n$ evaluations - exponential in $n$.
- **Probing neighbours:** from the current $\theta$ try a small step in each direction and move where $J$ drops. Better, but the number of directions also explodes with dimension.
- **Use the derivative:** we know the formula of $J$, so we can compute its slope directly and know which way is downhill.

> **Definition (derivative).** $f'(z) = \lim_{a \to 0} \frac{f(z+a) - f(z)}{a}$, the slope of the tangent at $z$ (when the limit exists and is finite). In practice we use symbolic rules instead of the limit.

> **Rule (chain rule).** $\big(f(g(z))\big)' = f'(g(z)) \cdot g'(z)$: differentiate the outer function at the inner value, then multiply by the derivative of the inner function.

> **Formula (MSE derivative, one parameter).** $$\frac{\partial J}{\partial \theta} = \frac{2}{m} \sum_{j} \left(\theta x^{(j)} - y^{(j)}\right) x^{(j)}$$ (the chain rule gives the factor $2(\cdot)$ from the square and $x^{(j)}$ from the inner term).

## Gradient descent
> **Definition (gradient).** $\nabla J(\theta)$ is the vector of partial derivatives $\partial J / \partial \theta_i$. It points in the direction of steepest *increase* of $J$.

> **Rule (gradient descent update).** Repeat $$\theta \leftarrow \theta - \alpha \nabla J(\theta)$$ until $J$ stops decreasing. $\alpha > 0$ is the learning rate (step size). We subtract because we want to go downhill. The starting $\theta$ may be random.

> **Example.** Data $(1, 2), (2, 4)$, model $h(x) = \theta x$, start $\theta = 0$, $\alpha = 0.1$. Gradient $= \frac{2}{2}\big[(0-2)\cdot 1 + (0-4)\cdot 2\big] = -10$, so $\theta \leftarrow 0 + 0.1 \cdot 10 = 1$. Next gradient $= (1-2) + (2-4)\cdot 2 = -5$, so $\theta = 1.5$, then $1.75, \dots \to 2$, the exact fit.

The loss curve over iterations should fall steeply at first and then flatten. The trained model is used on new inputs: $`\hat y = \theta^* x`$.

## Adding an intercept
A line forced through the origin is too rigid (e.g. small flats cost more per square metre, so price vs. area does not start at 0).

> **Formula (hypothesis with bias).** $h_\theta(x) = \theta_0 + \theta_1 x$. $\theta_1$ is the slope, $\theta_0$ the intercept (bias), where the line meets the $y$-axis.

The loss stays MSE and is still quadratic in the parameters; with two parameters its graph is an elliptic paraboloid (a bowl).

> **Formula (partial derivatives).** With $e_j = \theta_0 + \theta_1 x^{(j)} - y^{(j)}$:
>
> ```math
> \frac{\partial J}{\partial \theta_0} = \frac{2}{m}\sum_j e_j, \qquad \frac{\partial J}{\partial \theta_1} = \frac{2}{m}\sum_j e_j\, x^{(j)}
> ```
>
> A partial derivative differentiates with respect to one variable while treating the others as constants.

Both parameters are updated *simultaneously* with the same rule $`\theta_i \leftarrow \theta_i - \alpha\, \partial J/\partial\theta_i`$.

## Is the optimum guaranteed?
> **Property.** For linear regression with MSE the loss is convex (one bowl, one minimum), so gradient descent reaches the global minimum if $\alpha$ is small enough.

> **Warning.** For a non-convex loss gradient descent only finds *a* local minimum - like a hiker in fog who can only feel the slope underfoot. Too large an $\alpha$ can overshoot and diverge even on a convex bowl.

## In one minute
- Linear regression fits $h_\theta(x) = \theta_0 + \theta_1 x$ to labelled points.
- MSE loss: mean of squared errors; quadratic and convex in the parameters.
- Grid search and neighbour probing scale exponentially with the number of parameters.
- The gradient (vector of partial derivatives) gives the steepest uphill direction.
- Gradient descent: $\theta \leftarrow \theta - \alpha \nabla J$, all parameters at once.
- Convex loss + small enough $\alpha$ = global optimum; otherwise only a local one.
