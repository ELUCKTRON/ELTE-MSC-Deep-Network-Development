# 01 - Introduction to Machine Learning

> Summary of lecture 01 of Deep Network Development. Not official material.

## Why learn from data instead of coding rules
Classic programming means writing an explicit algorithm (e.g. a sorting routine). That stops working well in three situations:

1. We need many near-identical variants of one task, and writing each by hand is wasteful.
2. No algorithm is known, or the exact one is too expensive to compute.
3. The task can only be *shown*, not described: nobody can write rules for "is there a dog in this photo?", but we can collect photos labelled yes/no.

> **Idea.** Machine learning picks a model with adjustable parameters, defines the task through examples, and searches for the parameter values under which the model performs best on those examples.

ML is a poor fit when an exact, efficient algorithm already exists (sorting, lossless compression) or when an approximate answer is not acceptable.

## Three families of methods
| Family | What we get | Goal |
|---|---|---|
| Supervised | pairs (input, label) | predict the label of new inputs |
| Unsupervised | inputs only | find structure: clusters, compression, generation |
| Reinforcement | rewards after actions | choose actions that maximize future reward |

## Supervised learning
> **Notation.** Training set $`\{(x^{(j)}, y^{(j)})\}_{j=1}^{m}`$. A hypothesis $h_\theta$ with parameters $\theta$ maps an input to an estimate $\hat y = h_\theta(x)$. The true label is $y$.

> **Definition (loss).** A loss function $J(\theta)$ is a single scalar that grows as the estimates move away from the true labels and is 0 for a perfect fit, e.g. $J(\theta) = |h_\theta(x) - y|$. For vector labels a norm replaces the absolute value.

Training = find $`\theta^* = \arg\min_\theta J(\theta)`$ on the training set; then use $`h_{\theta^*}`$ to label new, unseen inputs.

> **Example.** Predict how many bicycles a town owns from its population. With $h_\theta(x) = \theta x$ and data showing roughly 0.4 bikes per inhabitant, a good parameter is $\theta \approx 0.4$, so a town of 50 000 gets $`\hat y \approx 20\,000`$.

The input need not be one number. A $128 \times 128$ RGB photo already has $`128 \cdot 128 \cdot 3 = 49\,152`$ input variables, so each example is a point in a space of that dimension. A straight line cannot map pixels to, say, age; a deep neural network can - it is just a much richer function with millions of parameters in $\theta$.

> **Definition (regression vs. classification).** *Regression:* the label is continuous (number of cars, age). *Classification:* the label comes from a finite set of categories (profession, digit 0-9).

Typical supervised applications: object detection and segmentation (label = boxes or pixel masks), pose estimation (joint coordinates), sentiment analysis (text to category), image captioning (image to sentence), machine translation (sentence to sentence).

> **Pitfall.** Supervised learning needs a correct answer for every example. Some questions have no single right answer, and labelling large datasets costs a lot of human work, while unlabelled data is plentiful.

## Unsupervised learning
Without labels the task must be defined differently. Common goals:

- **Clustering:** group similar points (customer segments, anomaly detection, classic image segmentation).
- **Compression / dimensionality reduction:** represent $x$ with fewer variables $z$, then reconstruct $\hat x$. The loss is the distance between $x$ and $\hat x$, so the input itself acts as the target. Works well only on data that resemble the training data (e.g. PCA trained on faces compresses faces well). Low-dimensional codes are cheaper to store and, at 2-3 dimensions, can be plotted.
- **Denoising / inpainting:** recover clean or missing parts of an input.
- **Generation:** learn the distribution of the data and sample new, plausible examples (diffusion models generate images by repeated denoising).

> **Note.** Large language models are first trained without labels on huge text corpora (predict the next token), then fine-tuned on partly supervised tasks.

## Reinforcement learning
An agent observes the state of an environment, acts on it, and sometimes receives a positive or negative reward. The goal is to choose actions that maximize the expected total future reward. Feedback is sparse, which causes the *credit assignment problem*: which of many earlier actions deserves the reward?

## Open questions of AI
- **Generalization:** did the model learn useful rules or just memorize the training set?
- **Explainability:** decision trees are easy to read but weak; neural networks are strong but opaque. A classifier may, for instance, recognize a horse from the grassy background instead of the animal.
- **Verification:** critical software is formally checked; deep models can only be tested empirically.
- **Safety:** adversarial attacks add tiny, targeted perturbations that flip a prediction, even in the physical world and without knowing the network's weights.

## Vocabulary
| Term | Synonyms |
|---|---|
| example | sample, data point, observation |
| input variable | feature |
| training | fitting |
| label | target, expected output, ground truth |
| prediction | estimate, $\hat y$ |
| parameters | weights, $\theta$ |
| loss function | cost function, $J$ |

## In one minute
- ML replaces hand-written rules with a parameterized model fitted to examples.
- Supervised: learn $h_\theta(x) \approx y$ from labelled pairs; regression for continuous labels, classification for categories.
- The loss $J(\theta)$ is one number measuring the mismatch; training minimizes it.
- Unsupervised: clustering, compression (reconstruct the input), denoising, generation.
- Reinforcement: maximize future reward from sparse feedback; credit assignment is hard.
- Key concerns: generalization vs. memorization, explainability, adversarial robustness.
