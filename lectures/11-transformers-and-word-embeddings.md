# 11 - Word Embeddings, Tokenization and Transformers

> Summary of lecture 11 of Deep Network Development. Not official material.

## Naive text representations
- **Characters as one-hot vectors:** characters carry no meaning of their own, and sequences become very long.
- **Words as one-hot vectors:** three problems. (1) Every word is an unrelated category, so "car" is as far from "automobile" as from "banana". (2) Words absent from the training data cannot be handled later. (3) Vectors as long as the vocabulary need huge weight matrices and hence lots of data to avoid overfitting.

## What a better representation needs
Small dense vectors, one per word, such that **similar meanings give similar vectors**. They should be learned **without labels**: unlabelled text is abundant, while labelled data covering every word is not.

> **Idea (distributional hypothesis).** Words that tend to appear in the same contexts tend to have similar meanings: "I drink hot *tea*" vs. "I drink hot *coffee*".

> **Definition (cosine similarity).** $`\cos\varphi = \dfrac{a \cdot b}{\lVert a\rVert\,\lVert b\rVert}`$: 1 for vectors pointing the same way, 0 for perpendicular ones.

## Word2Vec (2013)
Each word gets two learned vectors: its own **word vector** (columns of $W$, size $k \times n$ for $n$ words and $k$ dimensions) and a **context vector** (rows of $U$, size $n \times k$).

> **Method (one training step).** Take a word and a nearby word from the text, e.g. ("coffee", "hot"). (1) $Wx$ with one-hot $x$ just selects the word vector of "coffee". (2) $U(Wx)$ gives its dot product with the context vector of every word. (3) Softmax turns these into a probability for each word to appear nearby. (4) Cross-entropy against the true neighbour "hot" gives the loss; gradient descent updates $W$ and $U$. Then move on to the next pair.

Each single step has a high loss (many words can be neighbours), but over many pairs and with a small learning rate this averages out: words sharing contexts end up with similar vectors.

> **Property.** Directions in the embedding space encode relations, roughly language-independently: $v(\text{Paris}) - v(\text{France}) + v(\text{Italy}) \approx v(\text{Rome})$, and $v(\text{king}) - v(\text{man}) + v(\text{woman}) \approx v(\text{queen})$.

> **Method (using pretrained embeddings).** (0) Preprocess text into tokens (remove symbols, drop stop-words, stem/lemmatize, ...). (1) Train Word2Vec on a large corpus - or download one. (2) Feed the target model (e.g. an RNN) word vectors instead of one-hot vectors. (3) If the model outputs vectors, decode each to the nearest word vector.

Advantages: far fewer dimensions than one-hot, and a model can handle a word it never saw in training if the embedding places it near known words; training is faster.

## Subword tokenization
Word-level tokens lose information: stemming merges "hurt", "hurts", "hurting" into one token, and languages with many suffixes explode the vocabulary.

> **Method (Byte Pair Encoding).** Start with single characters as the vocabulary. Repeatedly find the most frequent adjacent pair of tokens in the corpus and merge it into a new token. Stop when the vocabulary reaches the chosen size.

> **Example.** Corpus "low low lower". Start: l, o, w, e, r, space. Most frequent pair: (l, o) (tied with (o, w)) -> "lo"; then (lo, w) -> "low". The corpus becomes [low, space, low, space, low, e, r]; the most frequent pair is now (low, space), 2 times (tied with (space, low)), so the next merge gives "low" + space as one token.

Small vocabularies give short pieces; larger ones keep frequent words whole while still splitting rare ones (e.g. "hurt" + "ing"). Benefits: no information is dropped, common words and suffixes get their own tokens automatically, any word can be represented, sequences are shorter than with characters. Alternatives: WordPiece, SentencePiece. Word2Vec works less well on subword tokens.

## Decoder-only Transformer
**Pretraining (unsupervised):** next-token prediction in N -> N form: from tokens $t-N, \dots, t-1$ predict $t-N+1, \dots, t$, with teacher forcing (the real text is the input). **Inference:** only the last prediction is needed; append it to the input and repeat.

> **Pitfall.** Self-attention ignores order: permuting the input just permutes the outputs. Position must be supplied explicitly.

Raw indices grow beyond what was seen in training; indices normalized to $[0,1]$ make the gap between neighbours depend on sequence length. Both are poor.

> **Definition (sinusoidal positional encoding).** Encode position $p$ by values of sine and cosine waves of different frequencies at $p$; add (or concatenate) this vector to the token vector. Phase differences reflect relative distances between tokens.

> **Definition (masked self-attention).** In next-token training, if every output could attend to every input, it could just read the answer from the next position. Masking sets the attention weights to all later positions to zero (in practice scores to $-\infty$ before the softmax), so output $t$ only sees inputs up to $t$.

> **Definition (multi-head attention).** Several attention heads in parallel, each with its own $W_Q, W_K, W_V$, learn different kinds of token relations (like multiple channels in a conv layer); their outputs are combined.

A Transformer block also contains layer normalization (similar to batch norm), a dense network applied to each position separately, and residual (skip) connections. The pretrained Transformer is itself a language model and replaces Word2Vec: input is usually one-hot subword tokens (e.g. BPE), and the model is later fine-tuned on a target task.

**GPT (2018):** decoder-only, next-token prediction, 512-token context, 12-24 layers, then supervised fine-tuning.

## Encoder-only Transformer
No mask: every token sees the whole input in both directions. **BERT (2018)** is pretrained on (a) restoring randomly masked tokens and (b) deciding whether two sentences follow each other. It yields *context-aware* embeddings (the same word gets different vectors in different sentences) and is fine-tuned for e.g. text classification.

## Encoder-decoder Transformer
For M -> N tasks such as translation. The encoder reads the source; the decoder generates the target with masked self-attention (inputs shifted by one: real text during training, own predictions at inference).

> **Definition (cross-attention).** Queries come from one sequence (the decoder), keys and values from another (the encoder output), linking each generated token to the relevant source tokens.

| Variant | Masking | Typical use |
|---|---|---|
| decoder-only | causal (one-directional) | generation, N -> N, N -> 1 |
| encoder-only | none | classification, embeddings, N -> N, N -> 1 |
| encoder-decoder | decoder causal | translation, M -> N |

> **Note (why decoder-only models grew largest).** Next-token prediction needs nothing but raw text, which exists in huge amounts. An encoder-decoder translator needs sentence pairs translated by people, so its training data runs out much earlier. A decoder-only model that is large enough also picks up skills nobody trained it for, such as translating (*emergent* abilities).

Chat assistants are decoder-only models pretrained on next-token prediction, then fine-tuned with supervised and reinforcement learning; training the largest models now costs on the order of a billion dollars.

## In one minute
- One-hot words have no similarity, no unseen words and huge dimensions.
- Word2Vec learns small vectors so that words with shared contexts are close; vector arithmetic captures relations.
- BPE merges frequent token pairs into a subword vocabulary of chosen size.
- Transformers need positional encodings; decoders use causal masks; multi-head attention learns several relations.
- Decoder-only (GPT) generates, encoder-only (BERT) understands, encoder-decoder translates via cross-attention.
- Pretrain without labels, then fine-tune on the target task.
