## 2. Key concepts: simple first, then in depth

Each concept below has a one-line **simple** version (say this first) and an **in-depth** version (use it if the examiner pushes).

### 2.1 Tokenisation (byte-level BPE)
- **Simple:** the text is chopped into sub-word pieces from a fixed list of 50,265, and each piece gets a number.
- **In depth:** BPE starts from the 256 bytes and repeatedly merges the most frequent adjacent pair. Being byte-level means any string can be encoded, so there is no `<unk>`. `Ġ` marks a leading space, so `" great"` (372) ≠ `"great"`. We require each label word to be one token (`assert len(ids) == 1` in `PromptEncoder.__init__`); otherwise "the probability of the word" would need several mask positions. GLUE text is pre-tokenised (`it 's`), so `'s` becomes `Ġ'` + `s`. That is harmless because RoBERTa saw similar text in pre-training.
- **Where:** `data.py: PromptEncoder.encode`; demonstrated in notebook §2.

### 2.2 Embeddings
- **Simple:** each token number looks up a learned list of 1,024 numbers that describes its meaning.
- **In depth:** an embedding matrix E ∈ ℝ^{50265×1024}, plus learned position embeddings (512 positions), plus LayerNorm. The MLM decoder is *tied* to E, so the "great" score at `<mask>` is a dot product with the input embedding of `Ġgreat`, plus a bias. That is why the label-word choice matters: semantically good label words already lie in the right direction.

### 2.3 Self-attention / Transformer encoder
- **Simple:** every word looks at every other word and decides how much to borrow from each one.
- **In depth:** softmax(QKᵀ/√d_k + M)V, with 16 heads of 64 dimensions. *M* = −∞ for padding (from `attention_mask`), so pads get weight 0. Then a feed-forward net 1024→4096→1024 with GELU, residual connections and LayerNorm, ×24 layers. √d_k keeps the dot products from growing with dimension, which would push the softmax into saturation. Being bidirectional, `<mask>` sees the whole review on both sides. Cost O(T²) per layer, which is fine at T ≈ 30.

### 2.4 Masked-language-model pre-training & the MLM head
- **Simple:** RoBERTa learned by filling in hidden words in a lot of text. We ask it to fill in one more blank.
- **In depth:** the head is dense(1024→1024) → GELU → LayerNorm → decoder (tied to E) + bias. It outputs vocabulary logits of shape [B, 50265]. We take 2 columns of it, giving [B, 2].

### 2.5 Prompt-based fine-tuning (template + verbaliser)
- **Simple:** instead of bolting on a new classifier, we turn the task into a fill-in-the-blank question: "… It was ___." → great/terrible.
- **In depth:** there are no new parameters, so zero-shot works (≈ 79 %). The starting point is already a good classifier, and the fine-tuning objective is aligned with pre-training. MeZO's theory needs exactly this property: a low effective rank of the Hessian, i.e. only a few directions matter. Without the prompt, a random 2×1024 head must be learned from zero. MeZO's random directions almost never hit those few useful head parameters (2,050 out of 355M), so it stays near chance.

### 2.6 Cross-entropy loss
- **Simple:** the penalty is large when the model puts low probability on the correct answer.
- **In depth:** 𝓛 = −mean log softmax(s)_y. It equals the negative log-likelihood, or KL(one-hot ‖ p) up to a constant. Its gradient with respect to the logits is p − onehot(y). It is smooth, which matters for finite differences (MeZO) as well as for backprop. MeZO can also optimise accuracy directly (paper Table 3), because it only needs values, not derivatives.

### 2.7 Backpropagation and Adam
- **Simple:** backprop works out exactly how to nudge every weight, but has to remember everything it computed on the way forward.
- **In depth:** reverse-mode autodiff costs about 2× the forward FLOPs and stores activations O(B·T·L·H). Adam keeps m and v per parameter. In fp32 that is 4 B (weights) + 4 B (grads) + 8 B (Adam) = 16 B per parameter, so 355M → about 5.7 GB before activations. For OPT-1.3B → about 21 GB, which does not fit on a 16 GB T4 (our memory experiment shows the OOM).

### 2.8 Zeroth-order optimisation / SPSA / MeZO
- **Simple:** wiggle *all* the weights a tiny bit in one random direction, see whether the loss goes up or down, and step the other way. Never store the direction; remember only the random seed that made it.
- **In depth:** projected_grad = (𝓛(θ+εz) − 𝓛(θ−εz))/2ε ≈ zᵀ∇𝓛. The update is −η·projected_grad·z. It is unbiased in expectation, but E‖ĝ‖² ≈ d‖∇𝓛‖², so the learning rate must be about 1/d smaller in the worst case (Lemma 2). Theorem 1 says the slowdown is really r (the effective rank of the Hessian), not d. In memory terms: z is regenerated 4 times per step from `torch.manual_seed(seed)`, so the extra memory is one tensor's worth of noise.

### 2.9 Learning rate and ε
- **Simple:** the learning rate sets the step size. ε sets how far we wiggle to measure the slope.
- **In depth:** MeZO uses lr 1e-6 vs FT 1e-5 (Adam's step is normalised per parameter; MeZO's step size is |pg|·|z_i| per coordinate). If ε is too big, curvature adds an O(ε²) error. If ε is too small, ℓ+ − ℓ− falls below floating-point resolution. Our ε-sweep (Fig. 7) measures exactly this.

### 2.10 Few-shot evaluation protocol & model selection
- **Simple:** we train on 32 sentences, choose the best checkpoint on 32 other sentences, and test once on 872 sentences never seen.
- **In depth:** LM-BFF sampling uses data seeds {13, 21, 42, 87, 100}. A tiny dev set makes checkpoint selection noisy: one dev example is worth 3.1 %. The test set is used only for reporting. Variance across seeds is large (paper std ≈ 1–2 points), which is why we report each seed.

### 2.11 Accuracy, precision, recall, F1, confusion matrix
- **Simple:** accuracy = % correct. The confusion matrix shows what kind of mistake: negatives called positive, or the reverse.
- **In depth:** precision_c = TP/(TP+FP), recall_c = TP/(TP+FN), F1 = harmonic mean. Macro-F1 averages over classes and exposes a bias toward one label (e.g. zero-shot leaning "great").

### 2.12 Mixed precision (fp32 vs fp16)
- **Simple:** fp16 numbers are half the size and faster on tensor cores, but less precise.
- **In depth:** fp16 has about 3 significant decimal digits (10-bit mantissa) and a maximum of 65,504. Autocast runs matmuls in fp16 and reductions/softmax in fp32. For MeZO the issue is cancellation: ℓ+ and ℓ− differ in roughly the 4th–6th digit. Our analysis shows the error at ε = 1e-3 in each precision, and that decides which one we use.
