# Fine-tuning with forward passes only: a small-scale reproduction of MeZO on RoBERTa-large and SST-2

**NLP semester lab project · reproduction of Malladi et al., *Fine-Tuning Language Models with Just Forward Passes*, NeurIPS 2023**
Code, raw results and the executed notebook: this repository (`notebooks/reproduction.ipynb`, `src/mezo_repro/`, `results/`).

<div class="abstract">

**Abstract.** Fine-tuning a language model with backpropagation needs several times the GPU memory of
running it. MeZO (Malladi et al., 2023) replaces the gradient with a two-forward-pass estimate along a random
direction (SPSA). It regenerates the direction from a seed instead of storing it, so training needs only the
memory of inference. We re-implement MeZO and three baselines from scratch and reproduce the paper's
RoBERTa-large result on SST-2 with 16 examples per class, using the paper's prompt and hyper-parameters on two
free 16 GB T4 GPUs. We scaled the budget down to 20k MeZO steps and 2 data seeds. MeZO reaches **91.1 %**
test accuracy (paper: 90.5 ± 1.2), against 91.6 % for Adam fine-tuning (paper: 91.9). The difference is not
statistically significant (exact McNemar, p = 0.16 and 0.10 per seed), and MeZO is far above zero-shot
prompting (83.6 %) and linear probing (84.1 %). Without the prompt, MeZO stays at the majority class (50.0 %;
paper 51.9 %). MeZO's peak memory equals inference for four models up to 1.3B parameters, while Adam
fine-tuning of OPT-1.3B does not fit on the GPU at all. Beyond the paper, we measure that one SPSA estimate has
cosine 4.7 × 10⁻⁵ with the true gradient, as theory predicts, and that ε = 10⁻³ keeps the estimate accurate in
fp16. We also find that MeZO's predictions are better calibrated than fine-tuning's, and that a complete MeZO
fine-tune can be stored as 195 KB of seeds and replayed bit-exactly. We document two discrepancies in the paper's
baselines: our zero-shot accuracy equals an independently published value, and the paper's linear-probing number
could not be reproduced with either of the official code's design choices.

</div>
