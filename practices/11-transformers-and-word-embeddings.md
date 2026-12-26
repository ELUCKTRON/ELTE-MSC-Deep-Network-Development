# 11 - Convolution by Hand and a CNN on Shifted Images

> Summary of exercise sheet 11 of Deep Network Development. Not official material.

## What the sheet is about
One exercise, "Filters and Shifts", on small $20 \times 20$ grey images of the letters T, L, H and U. It goes from a filter computed by hand, through output sizes and parameter counts, to a small convolutional network, and ends with the question what happens when the letter is not in its usual place. This page explains the methods on other, smaller examples.

## a) A filter by hand
Slide each $3 \times 3$ kernel over the image, without padding and with stride 1, and return the largest response and where it is. The kernels are two edge detectors (Sobel, horizontal and vertical direction) and an averaging box.

```math
O_{ij} = \sum_{a=0}^{k-1}\sum_{b=0}^{k-1} K_{ab}\, X_{i+a,\,j+b}
```

> **Rule.** Deep learning libraries compute the **cross-correlation**: the kernel is not flipped. `conv2d` does the same, so it can be used to check the loop version.

> **Example.** An image with a vertical edge and the kernel $[-1, 1]$ in both rows:
>
> ```math
> X = \begin{bmatrix} 0 & 0 & 5 \\ 0 & 0 & 5 \\ 0 & 0 & 5 \end{bmatrix}, \quad K = \begin{bmatrix} -1 & 1 \\ -1 & 1 \end{bmatrix} \;\Rightarrow\; O = \begin{bmatrix} 0 & 10 \\ 0 & 10 \end{bmatrix}
> ```
>
> The response is 0 on the flat part and large at the edge. The maximum is 10, first at position $(0, 1)$.

> **Method (position of the maximum).** `i, j = np.unravel_index(O.argmax(), O.shape)`. `argmax` works on the flattened array and returns the first maximum in row order. The position belongs to the output; the matching image patch starts at the same row and column.

> **Pitfall.** Convert the pixels to float first. With `uint8` a negative response wraps around to a large positive number.

## b) Output size and parameter count
Several stacks of convolution and pooling layers are given; find the output shape and the number of trainable parameters without running them.

```math
\text{size}_{out} = \left\lfloor \frac{\text{size}_{in} + 2p - k}{s} \right\rfloor + 1, \qquad \text{parameters} = (k^2\, C_{in} + 1)\, C_{out}
```

Pooling has no parameters, keeps the number of channels, and by default uses a stride equal to its kernel size.

> **Example.** Input $1 \times 28 \times 28$.
>
> | Layer | Output | Parameters |
> |---|---|---|
> | Conv, 8 filters, $k=5$, $p=2$ | $8 \times 28 \times 28$ | $(25 \cdot 1 + 1) \cdot 8 = 208$ |
> | MaxPool 2 | $8 \times 14 \times 14$ | 0 |
> | Conv, 16 filters, $k=3$, $s=2$ | $16 \times 6 \times 6$ | $(9 \cdot 8 + 1) \cdot 16 = 1168$ |
>
> Last size: $\lfloor (14 - 3)/2 \rfloor + 1 = 6$. Total: 1376 parameters.

> **Note.** The image size does not appear in the parameter formula. A fully connected layer from $28 \times 28$ to $8 \times 28 \times 28$ values would need almost 5 million weights.

## c) Training a fixed network
The network is two blocks of convolution, ReLU and pooling, followed by one linear layer with four outputs. Initial weights, batch order, optimizer and number of epochs are all given, so that everyone gets the same numbers. Asked are the validation loss after each epoch and the predictions for the test images.

> **Method (a run that can be repeated).** 1. Use `float64` for data and model. 2. Scale the pixels to $[0, 1]$ and add the channel axis: shape $(N, 1, H, W)$. 3. Copy the given weights under `torch.no_grad()`. 4. Take the batches in file order, without shuffling. 5. After each epoch compute the validation loss on all validation images in `eval` mode and without gradients. 6. Predict with `argmax(dim=1)`.

```python
class Net(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(4, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.head = nn.Linear(8 * 4 * 4, classes)      # for 16 x 16 images

    def forward(self, x):
        return self.head(self.features(x).flatten(1))
```

> **Pitfall.** The input size of the linear layer is channels × height × width after the last pooling: here $16 \to 8 \to 4$, so $8 \cdot 4 \cdot 4 = 128$. `flatten(1)` keeps the batch axis; `flatten()` alone mixes the samples.

## d) Shifted images
The same network is tested on letters moved a few pixels. Then it is trained again on images that are shifted by a given random amount in every epoch, and both versions are compared on the moved test images.

> **Rule (what a CNN gives for free).** A convolution is **equivariant**: move the input and the feature map moves with it. Pooling forgives shifts of a pixel or so. The final linear layer has one weight per position, so a larger shift changes the class scores.

> **Example.** Row $[0, 0, 9, 0, 0, 0]$, max pooling with size 2: $[0, 9, 0]$. Shifted by one: $[0, 0, 0, 9, 0, 0]$ gives $[0, 9, 0]$ again. Shifted by two: $[0, 0, 9]$, a different input for the linear layer.

> **Method (shift augmentation).** For image $i$ in an epoch: `torch.roll(x[i], shifts=(dy, dx), dims=(-2, -1))`, with new shifts every epoch. The label stays the same. Shift only the training images; validation and test keep their own form.

> **Pitfall.** `roll` moves pixels out on one side and in on the other. That is harmless while the letter has an empty border wider than the shift; otherwise pad with zeros and crop.

Expect the plain network to lose accuracy on moved letters and the augmented one to keep more of it. Its training loss usually falls more slowly, because the task is harder.

## Methods
- Cross-correlation with two loops, checked against `conv2d`; `np.unravel_index` for the position.
- Output size and parameter formulas for convolution and pooling.
- Finding the input size of the linear layer after `flatten(1)`.
- Repeatable training: fixed initial weights, fixed order, `float64`.
- Data augmentation with random shifts, and testing on shifted data.
