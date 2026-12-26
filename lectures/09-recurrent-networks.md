# 09 - Recurrent Neural Networks

> Summary of lecture 09 of Deep Network Development. Not official material.

## Why a new architecture
MLPs suit low-dimensional inputs where each variable has a fixed meaning; CNNs suit large inputs indexed along axes (pixels). Both expect inputs and outputs of a **fixed size**. Many tasks involve sequences of unknown length:

| Pattern | Example |
|---|---|
| N -> 1 | sentiment of a review, emotion in a speech clip |
| N -> N | a label for every frame of a video |
| 1 -> N | image captioning |
| M -> N | machine translation |

## The recurrent idea
- Read the sequence one element per step instead of all at once.
- Keep a **hidden state** $h_t$, a learned memory summarizing what was seen so far.
- Use the **same weights** at every step, so any length can be processed (weight sharing across time).

> **Formula (vanilla RNN).** $$h_t = \tanh(W_x x_t + W_h h_{t-1} + b_h), \qquad \hat y_t = W_y h_t + b_y$$ For $t = 1$ the $W_h h_{t-1}$ term is dropped (or $h_0 = 0$). Only five parameter tensors exist ($W_x, W_h, W_y, b_h, b_y$), whatever the sequence length.

Drawn *unrolled*, the RNN looks like a deep network with one layer per time step; drawn *recurrent*, it is one cell with a loop. For N -> 1 only the last output is used; for 1 -> N the input is given only at the first step.

> **Example.** Scalar RNN with $w_x = 1$, $w_h = 0.5$, no biases, input $1, 1$: $h_1 = \tanh(1) \approx 0.76$, $h_2 = \tanh(1 + 0.38) \approx 0.88$. The second state depends on both inputs.

## Loss and training
> **Rule (sequence loss).** Usually the mean of the per-element losses (MSE or cross-entropy at each step).

> **Pitfall.** Element-wise losses are poor for translation or captioning: two sentences can mean the same with different words in different positions.

> **Definition (BPTT).** Backpropagation through time: ordinary backpropagation on the unrolled graph. Gradients arriving at a shared weight from all time steps are summed (branching rule).

Long sequences make BPTT impractical: training must wait for the whole sequence, and the backward pass is very long.

> **Definition (truncated BPTT).** Stop backpropagating after a fixed number of steps. In practice, cut the series into overlapping windows and train on each window (or a batch of them) independently. Downside: dependencies longer than the window cannot be learned.

## Variants
- **Bidirectional RNN:** one RNN reads left-to-right, another right-to-left; their states are combined (sum, product or concatenation). Useful when $y_t$ depends on later inputs, but the whole sequence must be available.
- **Stacked RNN:** several RNN layers, each taking the previous layer's hidden states as input.

## Next-element prediction and generation
Task: predict the next element of a series, e.g. the next character of a text. Naively, characters are categories encoded as one-hot vectors (26 letters plus spaces, punctuation and special tokens).

- **N -> 1:** from elements $t-N, \dots, t-1$ predict element $t$. Wasteful: one training step teaches one prediction.
- **N -> N:** shift the window by one; from $t-N, \dots, t-1$ predict $t-N+1, \dots, t$. Every position gives a training signal.

> **Definition (special tokens).** `<START>` marks that nothing came before; `<END>` lets the network signal that the sequence is finished.

> **Definition (teacher forcing).** During training the input at each step is the *real* previous element from the data, not the network's own prediction. Information flows only forward, so the model cannot simply copy the answer from a later input.

> **Method (generation).** Feed `<START>`, take the predicted $\hat y_1$, feed it back as $x_2$, and continue until `<END>` is predicted. A deterministic model always produces the same text; to vary it, add noise/sample from the predicted distribution, or start from a prompt sequence.

Character-level RNNs trained on plays, LaTeX sources or C code produce text that looks locally plausible.

## Sequence-to-sequence (M -> N)
For translation, lengths differ, the output length is unknown, and word order may change, so the whole input must be read first.

> **Definition (seq2seq).** An **encoder** RNN reads the source sentence and compresses it into its final hidden state $h_M$; a **decoder** RNN starts from that vector and generates the target sentence token by token (optionally also seeing its previous output).

## Unstable gradients in time
Each backward step through the RNN cell multiplies the gradient by roughly $`\tanh'(\cdot)\, W_h`$ - and it is the **same** $W_h$ every step. So the vanishing/exploding effect is even worse than in deep feed-forward nets: vanilla RNNs rarely learn dependencies longer than about 10-15 steps.

## LSTM
> **Definition (LSTM, 1997).** Adds a second state, the **cell state** $c_t$, updated with gates (sigmoid outputs in $(0,1)$; $\odot$ = element-wise product):
> $f_t = \sigma(W_f[h_{t-1}, x_t] + b_f)$ - forget gate: what to erase from $c_{t-1}$;
> $i_t = \sigma(W_i[h_{t-1}, x_t] + b_i)$, $\tilde c_t = \tanh(W_c[h_{t-1}, x_t] + b_c)$ - what new content to write;
> $c_t = f_t \odot c_{t-1} + i_t \odot \tilde c_t$;
> $o_t = \sigma(W_o[h_{t-1}, x_t] + b_o)$, $h_t = o_t \odot \tanh(c_t)$ - what to output.

> **Property.** $\partial c_t / \partial c_{t-1} = f_t$ (along the direct path). With $f_t \approx 1$ the gradient passes back through time almost unchanged - the same "gradient highway" idea as residual networks, which came about 20 years later. The forget gate also gives explicit control over what is kept.

> **Definition (GRU, 2014).** A lighter gated cell with a single state: $h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde h_t$. If the update gate $z_t \approx 0$, the gradient flows from $h_t$ to $h_{t-1}$ unchanged. Fewer parameters, faster training.

Probing trained LSTMs shows some interpretable units (one tracks position in a line, one tracks open quotes, one tracks code nesting depth), but most units resist interpretation.

## In one minute
- RNNs process sequences step by step with a shared-weight cell and a hidden state.
- Patterns: N->1, N->N, 1->N, M->N (seq2seq with encoder and decoder).
- Train with (truncated) backpropagation through time; loss = mean of step losses.
- Next-token prediction uses teacher forcing; generation feeds predictions back in.
- Shared $W_h$ makes vanishing/exploding gradients severe in vanilla RNNs.
- LSTM/GRU gates create a near-identity path through time and learn long dependencies.
