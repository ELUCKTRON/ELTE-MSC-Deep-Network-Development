# Theory test 2: worked examples and common mistakes

Short number examples for the topics where points are lost most often, each with the full calculation. A row vector is one position of the sequence, if nothing else is written.

## 1. Learned or computed?

The most common mistake: a number that the network computes is counted as a parameter.

| Learned (counted as parameters) | Computed (never counted) |
|---|---|
| Weights and biases of dense layers | Activations, hidden states, latent vectors |
| Filters and biases of a convolution | Feature maps |
| $W_q, W_k, W_v$ of attention | $Q, K, V$, attention scores and attention weights |
| $w$ and $b$ of batch normalization | Mean and standard deviation of the batch |
| Embedding matrices | The embedding of one word in one sentence |

The batch size, the sequence length and the stride never change the number of parameters.

## 2. Causal mask

A token may look at itself and at earlier positions ($j \le i$). Only future positions are blocked. Set the blocked logits to $-\infty$ **first**, then use softmax, so the allowed weights still add up to 1.

**Example A.** Position 3, scaled logits $[0, 0, 0, 0]$, values $[3, 6, 12, 30]$

- masked logits: $[0, 0, 0, -\infty]$
- exponentials: $[1, 1, 1, 0]$
- weights: $[1/3, 1/3, 1/3, 0]$ (not $1/4$ each)
- output: $(3 + 6 + 12) / 3 = 7$

**Example B.** Position 2, scaled logits $[\ln 2, 0, \ln 4, \ln 8]$, values $[4, 10, 20, 30]$

- masked logits: $[\ln 2, 0, -\infty, -\infty]$
- exponentials: $[2, 1, 0, 0]$
- weights: $[2/3, 1/3, 0, 0]$
- output: $2/3 \cdot 4 + 1/3 \cdot 10 = 6$

Two kinds of masking: a **causal mask** hides future tokens (next-token prediction). **Masked-token prediction** hides some input words and guesses them from both sides; an encoder-only model uses this one and has no causal mask.

## 3. Shapes in attention

Queries come from a sequence with $N$ rows and $d$ features, keys and values from a sequence with $M$ rows and $d'$ features. One head, no bias, no output projection.

| Matrix | Shape |
|---|---|
| $W_q$, $W_k$, $W_v$ | $d \times d_q$, $d' \times d_q$, $d' \times d_v$ |
| $Q$, $K$, $V$ | $N \times d_q$, $M \times d_q$, $M \times d_v$ |
| Attention matrix $QK^T$ | $N \times M$ |
| Output | $N \times d_v$ |

Parameters: $d \cdot d_q + d' \cdot (d_q + d_v)$

**Cross-attention.** $N = 5$, $M = 7$, $d = d' = 12$, $d_q = 4$, $d_v = 6$

- $Q$ is $5 \times 4$, $K$ is $7 \times 4$ ($4 \times 7$ is $K^T$), $V$ is $7 \times 6$
- attention matrix $5 \times 7$: 35 computed weights
- output $5 \times 6$: 30 computed values
- parameters: $12 \cdot 4 + 12 \cdot 4 + 12 \cdot 6 = 168$

**Self-attention.** $d = 16$, $d_q = 8$, $d_v = 4$, 10 tokens

- parameters: $16 \cdot (8 + 8 + 4) = 320$
- scores: $10^2 = 100$. With 20 tokens there are 400 scores, but still 320 parameters.

A positional encoding is **added** to the embedding, so the size stays $d$. Only concatenation would give $2d$.

## 4. Autoencoder

**Forward pass** (column vectors). Do not forget the bias of the decoder.

$x = [2, -1, 3]^T$, $W_{enc} = [[1, 2, 0], [0, -1, 1]]$, $b_{enc} = [1, -2]^T$, $W_{dec} = [[2, 0], [1, -1], [0, 2]]$, $b_{dec} = [0, 1, -1]^T$

- $`z = W_{enc}\,x + b_{enc} = [0, 4]^T + [1, -2]^T = [1, 2]^T`$
- $`\hat{x} = W_{dec}\,z + b_{dec} = [2, -1, 4]^T + [0, 1, -1]^T = [2, 0, 3]^T`$
- $MSE = (0^2 + 1^2 + 0^2) / 3 = 1/3$ (divide by the 3 outputs, not by the size of $z$)
- parameters: $6 + 2 + 6 + 3 = 17$

**Shapes.** $12 \to 5 \to 12$ with biases, batch of 7 (column vectors)

- $W_{enc}$ is $5 \times 12$, $W_{dec}$ is $12 \times 5$ (output size first)
- parameters: $60 + 5 + 60 + 12 = 137$
- computed in one batch: $7 \cdot 5 = 35$ latent values and $7 \cdot 12 = 84$ outputs

**Rank.** A linear autoencoder $6 \to 2 \to 6$: $W_{dec} W_{enc}$ is $6 \times 6$, but its rank is at most 2. So it cannot copy every input.

**Denoising.** The target is the clean input. Clean $[1, 3, 5, 7]$, noisy $[2, 1, 6, 9]$, output $[1, 2, 5, 8]$

- MSE of the output: $(0 + 1 + 0 + 1) / 4 = 0.5$
- MSE if the network only copies the noisy input: $(1 + 4 + 1 + 4) / 4 = 2.5$

## 5. Formulas that are easy to mix up

- **Vanilla RNN:** $h_t = \sigma_h(W_h h_{t-1} + W_x x_t + b_h)$ and $`\hat{y}_t = \sigma_y(W_y h_t + b_y)`$. Do not forget $W_h h_{t-1}$.
- **Convolution:** $C_{out} \cdot (C_{in} \cdot K_h \cdot K_w + 1)$ parameters, with one bias per output channel. The stride changes only the output size.
- **Batch normalization:** $`\hat{x}_i = (x_i - \mu_B) / \sqrt{\sigma_B^2 + \varepsilon}`$, then $`w\,\hat{x}_i + b`$. The result has mean $b$ and standard deviation $|w|$ (without $\varepsilon$).
- **Balanced accuracy:** the mean of the recalls of all classes. For two classes: (recall of the positives + recall of the negatives) / 2.
- **Word2Vec:** $\hat{y} = \mathrm{softmax}(U W x)$, $W$ is $k \times n$, $U$ is $n \times k$, so $2nk$ parameters. For 1,000 words and size 50: 100,000. The input is the one-hot center word, the target is a one-hot neighbor word, and the loss is categorical cross-entropy.
- **Predicted embedding:** to turn it back into a word, take the word with the closest embedding.
- **Training or generating:** a Transformer trains on all positions in parallel, but it generates one token after the other.
