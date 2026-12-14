## 2. Background: the NLP concepts this project rests on

This section explains, from the ground up, every idea needed to follow the paper and the code. Each
concept is tied to the file and line where it appears in the implementation.

### 2.1 Text classification and the SST-2 task
Sentiment classification maps a piece of text *x* to a label *y* ∈ {negative, positive}. **SST-2** (Stanford
Sentiment Treebank, binary version; Socher et al., 2013) contains single sentences from movie reviews
(e.g. *"it 's a charming and often affecting journey ."*). It is part of the GLUE benchmark (Wang et al.,
2019). It has 67,349 training sentences and an 872-sentence validation set. GLUE keeps the test labels
hidden, so like the paper we use the validation set as our test set. The text in GLUE is already
lower-cased and split on spaces (note `it 's`). The only cleaning we apply is stripping the trailing
space (`data.py: clean_sentence`).

**Few-shot learning (k-shot).** Instead of all 67k examples, the model sees only *k* = 16 labelled examples
per class: 32 training sentences in total. A further 16 per class form a *development* (dev) set, which is
used only to pick the best checkpoint. This "true few-shot" protocol comes from LM-BFF (Gao et al., 2021).
It models a realistic situation in which a practitioner has a handful of labelled examples, and it tests how much a pre-trained model already
"knows". Results vary a lot with which 32 examples are drawn, so the paper averages over 5 *data seeds*.

### 2.2 Tokenisation: byte-level BPE
Neural networks work on integer ids, not strings. RoBERTa uses **byte-level Byte-Pair Encoding** (BPE;
Sennrich et al., 2016; Radford et al., 2019). The vocabulary starts as the 256 possible bytes, and the most
frequent adjacent pair is merged repeatedly until there are 50,265 symbols. Frequent words become a single token, and
rare words split into sub-words, so there is never an "unknown word". A space is attached to the *following*
word and printed as `Ġ`. So `" great"` → `Ġgreat` (id 372) and `"great"` at the start of a text → a different
id. This is why our label words are written with a leading space (`data.py: LABEL_WORDS`) and why the code
asserts that each label word is exactly one token.

Special tokens: `<s>` (id 0, the "[CLS]" position), `</s>` (2, end/separator), `<pad>` (1) and `<mask>` (50264).

### 2.3 Embeddings
Each token id indexes a row of the **embedding matrix** *E* ∈ ℝ^{50265×1024}, which gives a dense
1024-dimensional vector. A learned **position embedding** (RoBERTa: up to 512 positions) is added, because
self-attention by itself ignores word order. The result is LayerNorm-ed and becomes the input to layer 1.
Interesting detail: RoBERTa's MLM output layer reuses (*ties*) the same matrix *E* to score words, so
"which word fits here?" is literally a dot product with the word's input embedding.

### 2.4 The Transformer encoder and self-attention
RoBERTa-large has 24 identical layers. Each layer has two sub-layers, each wrapped in a residual connection and
LayerNorm:

1. **Multi-head self-attention.** For token vectors *H* ∈ ℝ^{T×1024}, each of 16 heads computes
   *Q = HW_Q, K = HW_K, V = HW_V* (64 dimensions per head) and
   **Attention(Q,K,V) = softmax(QKᵀ/√64 + M) V**.
   Each token's new vector is a weighted average of all tokens' values, and the weights measure query–key
   similarity. *M* is −∞ at padding positions. This is how the `attention_mask` from our collate function stops
   the model from attending to `<pad>`. The 16 heads are concatenated and projected back to 1024 dimensions.
   Because it is bidirectional, the `<mask>` token can attend to every word of the review.
2. **Position-wise feed-forward network**: 1024 → 4096 (GELU) → 1024, applied to each token separately.

Output: one contextual vector per token, `last_hidden_state` ∈ ℝ^{B×T×1024}.

### 2.5 Pre-training: masked language modelling (MLM)
RoBERTa (Liu et al., 2019) was pre-trained on about 160 GB of text by hiding 15 % of tokens and predicting them.
The **MLM head** maps the final hidden vector *h* to a distribution over the whole vocabulary:
*p(w | context) = softmax(E · LN(GELU(W h)) + b)*. Predicting "great" vs "terrible" after "It was" is *exactly*
the kind of thing it learned to do.

### 2.6 Prompt-based fine-tuning: template + verbaliser
Standard fine-tuning (Devlin et al., 2019) puts a **new, randomly initialised** linear layer on the `<s>`
vector and trains it with the rest of the network. With 32 examples that new layer starts from nothing.
**Prompt-based fine-tuning** (Schick & Schütze, 2021; Gao et al., 2021) instead rewrites the input with a
*template* and maps each class to a *label word* (the **verbaliser**):

```
<s> it 's a charming and often affecting journey . It was <mask> . </s>
             negative ↔ " terrible"       positive ↔ " great"
```

The class score is the MLM logit of the label word at `<mask>`, and the softmax is taken over the two label words only
(`model.py: PromptMLMClassifier.forward`). Benefits: (i) **zero new parameters**, so the model works
*zero-shot*; (ii) the fine-tuning task looks like the pre-training task, so the starting point is already
good and the loss landscape near it is well behaved. Point (ii) is exactly the assumption MeZO's theory
relies on (Section 3.4).

### 2.7 Objective, loss and metrics
**Cross-entropy loss** over the *C* = 2 classes for a batch of *B* examples:

  𝓛(θ) = −(1/B) Σᵢ log softmax(sᵢ)_{yᵢ},  where sᵢ = (logit of "terrible", logit of "great") for example *i*.

It is the negative log-likelihood of the correct label. It is differentiable (needed by backprop), and it is the
loss MeZO evaluates twice per step.
**Accuracy** = fraction of test sentences where argmax_c p(c|x) equals the gold label. This is the paper's metric,
and it is appropriate because SST-2's test split is nearly balanced (428 negative / 444 positive). We also
report **precision, recall and F1** per class (F1 = 2PR/(P+R)) and **macro-F1** (the mean of the two class
F1s), which would reveal a model biased towards one class even when accuracy looks fine.

### 2.8 Training by backpropagation: what it costs
Fine-tuning (FT) minimises 𝓛 with gradient-based updates. **Backpropagation** applies the chain rule
backwards through the 24 layers to obtain ∇𝓛(θ) for all 355M parameters. To do so it must **store every
intermediate activation** from the forward pass. **Adam** (Kingma & Ba, 2015) then keeps two extra tensors per
parameter: the running means of the gradient and of the squared gradient. It updates
θ ← θ − η · m̂/(√v̂ + ε_A). Memory for FT ≈ weights + gradients + 2 Adam states + activations. That is about 4×
the weights before activations, and the activations grow with batch size × sequence length × layers. Inference
needs only the weights plus one layer's activations at a time. This gap (up to 12× in the paper) is the problem MeZO
attacks.

Other training terms used in the code: an **epoch** is one pass over the training set (32 examples, so 4 FT batches of 8). The
**learning rate schedule** for FT decays linearly to 0. **Gradient clipping** rescales the gradient if its norm > 1.
**Dropout** (p = 0.1) randomly zeroes activations during FT as a regulariser.

### 2.9 Zeroth-order optimisation and SPSA
A *zeroth-order* (ZO) method uses only **function values**, never derivatives. The simplest
idea is a finite difference: the slope of 𝓛 in direction *z* is
  (𝓛(θ + εz) − 𝓛(θ − εz)) / 2ε ≈ zᵀ∇𝓛(θ)  (central difference; error O(ε²)).
**SPSA** (Simultaneous Perturbation Stochastic Approximation; Spall, 1992) picks *z* ~ N(0, I_d) at random
and uses ĝ = [that scalar] · z as a gradient estimate. Because E[zzᵀ] = I, E[ĝ] ≈ ∇𝓛, so the estimate is unbiased.
But its variance is huge: E‖ĝ‖² = (d + n − 1)/n · E‖∇𝓛‖² (paper Lemma 2), and *d* = 355 million here.
Classical theory therefore predicts that ZO is about *d* times slower than SGD. The surprise of the paper is
that for fine-tuning a pre-trained, prompted LM it is not (Section 3.4).
