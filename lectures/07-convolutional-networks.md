# 07 - Evaluation Metrics, Regularization and Convolutional Networks

> Summary of lecture 07 of Deep Network Development. Not official material.

## Measuring performance
The test loss (e.g. "cross-entropy 0.74") is hard for humans to interpret, so we also report metrics.

> **Formula (regression metrics).** $\mathrm{RMSE} = \sqrt{\frac{1}{m}\sum_j (\hat y_j - y_j)^2}$ (same unit as the label); $\mathrm{MAE} = \frac{1}{m}\sum_j |\hat y_j - y_j|$ (less sensitive to outliers).

For binary classification count true/false positives/negatives (TP, FP, TN, FN):

> **Formula (classification metrics).** Accuracy $= \frac{TP + TN}{TP + TN + FP + FN}$; precision $= \frac{TP}{TP + FP}$ (how many predicted positives are real); recall $= \frac{TP}{TP + FN}$ (how many real positives were found).

> **Pitfall.** With imbalanced classes these mislead. 95 healthy and 5 sick patients: a model that always says "healthy" has 95% accuracy and, taking "healthy" as positive, 100% recall - yet it is useless.

> **Definition (balanced metrics).** Treat each class $k$ in turn as "positive" and all others as "negative", compute the metric, then average over the $K$ classes. Averaged recall is called balanced accuracy. In the example above it is $`(100\% + 0\%)/2 = 50\%`$.

The **confusion matrix** counts, for each true class (row), how often each class was predicted (column); a perfect classifier gives a diagonal matrix.

## MLPs on images and overfitting
An MLP with one hidden layer of 800 neurons on MNIST ($784 \to 800 \to 10$) has $`784 \cdot 800 + 800 + 800 \cdot 10 + 10 = 636\,010`$ parameters for 60k examples - plenty of room to overfit. Besides simpler models, L2 and early stopping:

- **Data augmentation:** create new examples by label-preserving transformations. Photos: shifts, rotations, flips, colour/brightness changes, cropping, noise. Digits: small shifts and rotations (no flips - a mirrored "7" is not a "7"). Audio: time stretch, pitch shift, noise.
- **Noise:** adding Gaussian noise to the input stops the network from memorizing exact pixel-level coincidences.
- **Dropout:** randomly set a fraction of the hidden activations to zero in each training step.

> **Mistake.** Applying noise or dropout during validation or prediction. They are training-only; because of them, the reported training loss looks worse than the model actually is.

Dropout slows training but often improves results noticeably. With augmentation and regularization a large MLP reaches better-than-human accuracy on MNIST.

## Why MLPs fail on large images
On high-resolution photos (ImageNet: 1000 classes, about 3 million input values) an MLP is near chance level. In tabular data each input has a fixed meaning (weight, age); in an image any pixel may show any part of any object. An MLP would have to learn every pattern separately at every location, size and orientation.

Wanted instead: (1) a pattern learned once should be recognized **anywhere** (translation invariance/equivariance), and (2) learn **small** local patterns, which vary less than whole objects.

## Convolution
> **Definition (2D discrete convolution as used in CNNs).** Slide a small filter (kernel) $w$ over the image $x$; at each position take the dot product of the filter with the patch under it:
>
> ```math
> y_{i,j} = \sum_{u}\sum_{v} w_{u,v}\, x_{i+u,\, j+v} + b
> ```
>
> The output (heatmap, feature map) has one value per valid filter position: an $H \times W$ input and $k \times k$ filter give $(H-k+1) \times (W-k+1)$.

High output values mark places where the image matches the filter's pattern. Fixed filters are used in image editing (blur, edge detection); a **convolutional layer** instead *learns* the filter values and biases by gradient descent and applies an activation such as ReLU.

> **Example.** Input patch $`\begin{pmatrix}0 & 1\\ 1 & 1\end{pmatrix}`$, filter $`\begin{pmatrix}1 & 0\\ 0 & 1\end{pmatrix}`$: output $0\cdot1 + 1\cdot0 + 1\cdot0 + 1\cdot1 = 1$.

> **Rule (channels).** A layer with $P$ input channels and $Q$ filters: each filter has shape $P \times k \times k$; its $P$ per-channel responses are summed (plus one scalar bias) into one output map. Result: $Q$ output channels. Parameters: $Q(Pk^2 + 1)$.

Colour images have 3 input channels; stacked conv layers take the previous layer's $Q$ maps as channels.

## Pooling
For classification we rarely need exact pixel positions, so heatmaps are downsampled.

> **Definition (pooling).** Split each channel into blocks (e.g. $2 \times 2$) and replace each block by its maximum (*max pooling*) or mean (*average pooling*). Block $`\{5, 2, 2, -1\}`$: max 5, average 2.

Pooling halves the resolution (for $2\times2$) and has no parameters. It lets the next conv layer see a larger region of the original image - it enlarges the **receptive field**.

## A classic CNN: LeNet-5
conv (6 filters $5\times5$) -> pool -> conv (16 filters $5\times5$, 6 channels) -> pool -> flatten -> fully connected layers -> output. Early layers detect edges, corners and shading; later ones detect digit parts; the dense layers do the final regression or classification. Alternating conv and pooling gives **hierarchical** pattern recognition: big patterns are built from small ones.

## Beyond images
Convolution works whenever inputs are indexed along one or more axes with equivalent roles: 1D for audio and time series, 2D for images, spectrograms and game boards, 3D for CT/MRI volumes.

> **Definition (invariance vs. equivariance).** A conv layer is translation *equivariant*: shift the input and the heatmap shifts the same way. A trained CNN classifier is (ideally) translation *invariant*: shift the input and the predicted class stays the same.

## In one minute
- Report RMSE/MAE or accuracy/precision/recall; use balanced versions for imbalanced classes.
- Fight overfitting with augmentation, input noise and dropout - only while training.
- MLPs do not scale to images: no reuse of patterns across positions.
- A conv layer slides learned filters over the input; $Q$ filters of shape $P \times k \times k$.
- Pooling downsamples and grows the receptive field; conv + pool stacks build a hierarchy.
- Conv layers are equivariant; a trained CNN is (ideally) invariant to shifts.
