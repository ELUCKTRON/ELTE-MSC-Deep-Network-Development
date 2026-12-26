# 10 - Attention and Self-Attention

> Summary of lecture 10 of Deep Network Development. Not official material.

## Representing text
Text can be fed to a network as a sequence of characters, a sequence of words (each a one-hot category), or - covered next lecture - subword tokens and learned word embeddings.

## What is wrong with RNNs
1. **Slow:** time steps must be computed one after another. Training can be parallelized only across a batch, which variable or very long sequences make awkward; inference on one sequence cannot be parallelized at all.
2. **Fixed-size memory:** the network cannot look back at earlier inputs. It must decide in advance what to keep, and everything has to fit into one hidden vector, however long the sequence.
3. **Long backpropagation paths:** unstable gradients.

In a seq2seq translator the encoder must squeeze the whole source sentence into its last hidden state - a **bottleneck** - and the gradient has a long way back to early words.

## Attention in seq2seq
> **Idea.** Let the decoder look at *all* encoder states $h_1, \dots, h_M$, not only the last, and pick out the ones most useful for the next output word.

> **Method (seq2seq attention, one decoder step).** (1) Score each encoder state against the current decoder state: $e_i = f(s_{t-1}, h_i)$, where $f$ is a small learned network (or a dot product). (2) Normalize: $`\alpha_i = \mathrm{softmax}(e)_i`$, so the weights sum to 1. (3) Context vector $c_t = \sum_i \alpha_i h_i$. (4) New decoder state $s_t = g(s_{t-1}, c_t)$, optionally also using the previous output $y_{t-1}$; $g$ is typically a dense layer.

> **Example.** Translating "the red car" into a language with a different word order: when the decoder is about to emit the word for "car", a well-trained model gives most weight to the encoder state of "car" (say $\alpha = 0.8$) and little to "the" ($0.05$), so $c_t \approx h_{\text{car}}$.

Plotting $\alpha$ for all output/input word pairs gives an **alignment matrix**: words with matching meaning light up, even when the order differs. A bidirectional RNN encoder helps, since each $h_i$ then carries context from both sides. Attention models keep their quality on long sentences, where plain seq2seq degrades.

> **Definition (soft vs. hard attention).** *Soft:* use the weighted sum of all states (differentiable). *Hard:* use only the single highest-scoring state - this choice is not differentiable, so it cannot be trained with plain gradient descent.

Attention also links modalities: in image captioning the encoder is a CNN, its feature-map positions play the role of encoder states, and the decoder attends to the image region relevant to the next word.

## From attention to a layer
Seq2seq attention does one matching step between input and output. Turning attention into a standalone, stackable layer allows many rounds of relating elements to each other. **Self-attention** relates each element of a sequence to every element of the *same* sequence, itself included.

> **Idea (search-engine analogy).** A *query* describes what you look for, each page has *keys* describing it and a *value* that is its content. Compare the query with all keys; return a mix of the values, weighted by how well each key matched. Scores need not be symmetric: $q_1$ may match $k_2$ well while $q_2$ matches $k_1$ poorly.

> **Formula (self-attention).** Stack the input sequence as rows of $X$ ($M \times d$). With learned matrices $W_Q, W_K, W_V$:
>
> ```math
> Q = XW_Q,\quad K = XW_K,\quad V = XW_V,\qquad \mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
> ```
>
> The softmax is taken row by row, so each output is a weighted average of the value vectors.

> **Rule (why divide by $\sqrt{d_k}$).** Dot products of longer vectors tend to be larger. Large softmax inputs saturate it, its gradient nears zero (like a sigmoid), and training stalls. Scaling keeps the scores in a reasonable range.

> **Pitfall.** Returning weighted *keys* would mix "descriptions"; separate values let the layer return content that differs from what is used for matching.

> **Example.** Two tokens, $d_k = 1$: $q = (1, 0)$, $k = (2, 0)$, $v = (10, 20)$. Scores for token 1: $q_1 k^\top = (2, 0)$, softmax $\approx (0.88, 0.12)$, output $\approx 0.88 \cdot 10 + 0.12 \cdot 20 = 11.2$. For token 2 the scores are $(0, 0)$, so the output is the plain average, 15.

**Two kinds of weights.** $W_Q, W_K, W_V$ are learned and fixed after training; they mix the feature dimensions of each element. The attention matrix is *not* a parameter: it is computed from the content of each new input and mixes information *across* sequence positions. Dense and conv layers use only fixed weights.

Stacking self-attention layers gives the **Transformer** (2017), the basis of GPT-style models; visualizations of trained models show heads attending to related words.

## Pros and cons of attention
- Shorter gradient paths between distant elements, so unstable gradients matter less.
- Long-range relations do not have to be squeezed into one memory vector.
- All scores can be computed in parallel.
- Cost: every element is compared with every other, so time and memory grow quadratically with sequence length.

## In one minute
- RNNs are sequential, have a fixed-size memory and long gradient paths.
- Seq2seq attention: score encoder states, softmax, take the weighted sum as context.
- Soft attention is differentiable; hard attention is not.
- Self-attention: $\mathrm{softmax}(QK^\top/\sqrt{d_k})V$ with learned $W_Q, W_K, W_V$.
- Attention weights depend on the input; projection weights are learned parameters.
- Parallel and good at long range, but quadratic in sequence length.
