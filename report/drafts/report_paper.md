## 3. The original paper

**Malladi, S., Gao, T., Nichani, E., Damian, A., Lee, J. D., Chen, D., & Arora, S. (2023). *Fine-Tuning
Language Models with Just Forward Passes*. NeurIPS 2023.** Princeton University.

### 3.1 Problem and motivation
LLMs keep growing, and fine-tuning them by backpropagation needs far more GPU memory than running them. The
authors measure up to **12× the memory of inference** for OPT-13B with Adam. In their words, a single A100-80GB
can run inference on a 30B model, but Adam fine-tuning on it is feasible only up to about 2.7B. Parameter-efficient methods
(LoRA, prefix-tuning) help but still store activations for backprop: about 6× inference in their profiling.
Earlier ZO methods avoided backprop but (a) were believed far too slow for millions of parameters, and
(b) a naive implementation stores *z*, which **doubles** memory. **Target users:** practitioners and
researchers with limited GPUs who want to adapt a large pre-trained model, and anyone who needs to optimise
a **non-differentiable** objective such as accuracy or F1 directly.

### 3.2 Method (Algorithm 1)
```
for t = 1..T:
    sample minibatch B, sample integer seed s
    θ ← θ + ε z(s)        ;  ℓ+ = L(θ; B)        # z regenerated from s, in place
    θ ← θ − 2ε z(s)       ;  ℓ− = L(θ; B)
    θ ← θ + ε z(s)                               # back to θ
    g  = (ℓ+ − ℓ−) / 2ε                           # "projected_grad", one scalar
    θ ← θ − η g z(s)                              # regenerate z(s) once more
```
The **contributions** beyond classical ZO-SGD are:
1. **In-place, seed-based implementation.** *z* is never materialised for the whole model. Resetting the
   RNG to *s* reproduces it tensor by tensor, so memory = inference + the largest single weight matrix.
2. **Compatibility.** MeZO plugs into full-parameter tuning, LoRA and prefix-tuning, works with momentum and
   Adam variants, and can optimise non-differentiable objectives (Table 3: accuracy, F1).
3. **Large-scale evidence.** RoBERTa-large on 6 tasks (Table 18), OPT-13B/30B/66B on SuperGLUE and QA
   (Tables 1–2): MeZO beats zero-shot, in-context learning and linear probing, and comes within about 1 % of FT on
   7 of 11 tasks with OPT-13B.
4. **Theory explaining why it is not d-times slower.** Under a *local effective-rank* assumption on the
   Hessian (tr(H)/‖H‖_op ≤ r), the per-step loss decrease depends on *r*, not on *d* (Theorem 1). Pre-trained
   LMs fine-tuned with a prompt plausibly have small *r*.

### 3.3 Claims we test
| ID | Claim | Paper evidence | Our test |
|---|---|---|---|
| C1 | MeZO is far better than zero-shot and LP, and approaches FT | Table 18: SST-2 k=16: 79.0 / 76.0 / **90.5** / 91.9 | Same table row, 2 seeds, 20k instead of 100k steps |
| C2 | The prompt is crucial for MeZO | Table 5: 89.6 (prompt) vs 51.9 (no prompt) at 10k forward passes | Same budget (5k steps), 2 seeds |
| C3 | MeZO needs about the memory of inference; FT needs much more | Fig. 3 / Table 22 (OPT, A100) | Same measurement on a T4 for OPT-125M/350M/1.3B and RoBERTa-large |
| C4 *(own)* | Each SPSA step is an extremely noisy gradient estimate, yet training works | Lemma 2 / Sec. 4 (theory only) | Measured cosine and finite-difference error against the true gradient |

### 3.4 Assumptions and where the method should fail
* The fine-tuning loss must have a **low effective rank** near the starting point. That holds when the task
  is close to pre-training: hence the prompt. Without a prompt, a random classifier head must be learned
  from scratch and MeZO should barely move (claim C2).
* It needs **many more steps** than FT (100k vs 1k here). One MeZO step is cheaper than one FT step,
  but the total compute is often similar or higher for small models.
* **Low numerical precision.** The loss difference ℓ+ − ℓ− is tiny (about ε·zᵀ∇𝓛). In fp16 it can be swamped by
  rounding (we measure this in §6.4).
* For tasks far from pre-training (new output spaces, long generation), the low-rank assumption is less
  plausible. The paper's own gap to FT is largest on SNLI/MNLI (about 9–11 points at k=16).
