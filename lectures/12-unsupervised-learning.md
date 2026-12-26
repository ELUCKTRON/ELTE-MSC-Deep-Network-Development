# 12 - Unsupervised Learning

> Summary of lecture 12 of Deep Network Development. Not official material.

## Why learn without labels?
Labelling is slow and expensive, while raw data (text, photos, sensor logs) is almost free. In unsupervised learning the training set holds only inputs $x_1, \dots, x_m$ and no targets. The price: nothing says what a correct output is, so every method must bring its own objective.

| Task | Result | Is the goal clear? |
|---|---|---|
| Clustering | a group number per sample | no: depends on the algorithm and the data |
| Dimension reduction | a shorter vector per sample | yes: small reconstruction error for a given size |
| Sample generation | new samples like the data | partly: match the data distribution |
| Pre-training | useful starting weights | yes: solve a made-up task on raw data |

## Clustering
> **Definition (clustering).** Give samples that are close to each other the same group label, and samples that are far apart different ones. "Close" needs a distance, for example the Euclidean distance.

Uses: groups of similar customers, splitting an image into regions, finding outliers that fit no group.

> **Pitfall.** Two algorithms can return different groupings of the same data, and without labels neither is provably wrong. The user must judge whether the groups make sense.

## Dimension reduction
> **Definition (dimension reduction).** Describe each sample with fewer variables so that the original can be rebuilt with as little error as possible.

Here the problem is well posed: there is a constraint (code size) and a quantity to minimise (reconstruction error). It is used for compression, for giving a simpler model a compact input, and for drawing high-dimensional data in 2D or 3D.

## Autoencoders
> **Definition (undercomplete autoencoder).** An encoder network maps the input $x$ to a code $z$ with fewer elements than $x$; a decoder network maps $z$ back to $\hat x$. Both are trained together to make $\hat x$ equal to $x$, usually with the mean squared error. The input is its own target.

$$z = f_{enc}(x), \qquad \hat x = f_{dec}(z), \qquad L = \frac{1}{n}\sum_{i=1}^{n}(x_i - \hat x_i)^2$$

> **Example.** A $32 \times 32$ grey image has 1024 values. With $|z| = 64$ the code is 16 times shorter. Raising $|z|$ to 256 gives sharper pictures but only 4 times less data.

- The compression is **lossy**, like JPEG or MP3: details that the small code cannot hold are gone.
- It is also **specialised**: a network trained on faces rebuilds faces well and other pictures badly, because it learned what faces have in common.

### Why the constraint matters
Take the simplest case: one linear encoder and one linear decoder, no activation. Then

```math
\hat x = W_{dec} W_{enc}\, x = W x .
```

> **Rule (no constraint, no learning).** If the code is as long as the input, $W$ can become the identity matrix. The loss is 0 and the network has learned nothing about the data.

> **Example (bottleneck).** Let $x$ have 3 elements and $z$ only 1. Then $W_{dec}W_{enc}$ is a $3 \times 3$ matrix of rank 1, so it cannot be the identity (rank 3). The best it can do is to keep the one direction along which the data varies most.

Two ways to block the identity solution:
1. a **bottleneck**: the code is smaller than the input;
2. a **changed task**: the input is damaged, so copying it gives a wrong answer.

### Denoising autoencoder
> **Method (denoising).** 1. Take a clean sample $x$. 2. Add random noise to get $\tilde x$. 3. Feed $\tilde x$ to the network. 4. Compute the loss against the clean $x$.

To remove noise, the network must know what clean data looks like. No labels are needed, but clean samples are. The same idea with other kinds of damage gives other tools: hide a region (fill in missing parts), remove colour (colourise), shrink the picture (super-resolution).

> **Pitfall.** The loss compares with the clean sample, not with the noisy input. With the noisy one as target, copying would be perfect again.

## Generating samples
A model that knows the distribution of the data can tell likely points from unlikely ones, and can draw new points that look real.

> **Example.** Heights and weights of adults form a cloud. $(175\text{ cm}, 70\text{ kg})$ lies in the dense part; $(150\text{ cm}, 140\text{ kg})$ is very unlikely, though each number alone is possible. A generator should mostly produce points of the first kind.

Image generators such as Stable Diffusion rely on denoising: start from pure noise and remove a little of it many times.

## Unsupervised pre-training
Very large networks (GPT-3 has 175 billion parameters) would need far more labelled data than exists. The way out has two stages.

> **Method (pre-train, then fine-tune).** 1. Train on a huge unlabelled set with a task whose target comes from the data itself: predict the next token, or repair damaged text. 2. Continue on a small labelled set for the real task. As in transfer learning, the last layers can be replaced and the early ones may be frozen.

> **Example (free targets).** The sentence "the robot opens the door" gives four training pairs without any annotator: *the* → *robot*, *the robot* → *opens*, *the robot opens* → *the*, *the robot opens the* → *door*.

### How a chat assistant is built
| Step | Data | What the model gains |
|---|---|---|
| 0. Pre-training | hundreds of billions of tokens of raw text | language and most of its knowledge |
| 1. Supervised fine-tuning | about ten thousand question-answer pairs | answers questions instead of only continuing text |
| 2. Critic model | about a hundred thousand answers ranked by people | a second network that scores answers |
| 3. Reinforcement learning | scores from the critic | answers that people prefer |

> **Note.** The human-made data is tiny compared with the raw text. Steps 1 to 3 shape the behaviour; the knowledge comes mostly from step 0.

## In one minute
- Unsupervised learning uses inputs only; the objective has to be designed.
- Clustering groups close samples; its result has no single correct answer.
- Dimension reduction trades code size against reconstruction error.
- An autoencoder is encoder + code + decoder, trained to rebuild its own input.
- Without a constraint it can learn the identity: loss 0, no value. A small code or a denoising task prevents that.
- A denoising autoencoder sees the damaged input and is scored against the clean one.
- Generators learn which samples are likely; diffusion models generate by repeated denoising.
- Large language models: unsupervised pre-training first, then fine-tuning with little human-made data and a critic.
