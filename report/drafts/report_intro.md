## 1. Introduction and motivation

Fine-tuning a pre-trained language model is the default way to adapt it to a
new task, but it needs several times the memory of running the model. Backpropagation
has to keep every intermediate activation for the backward pass; it then stores a
gradient for every parameter, and Adam keeps two more running averages per
parameter. For a model with *d* parameters the training state is roughly 4*d*
numbers plus activations, against *d* for inference. Malladi et al. (2023) report
that fine-tuning with Adam needs up to 12× the GPU memory of inference (OPT-13B).
Memory, not arithmetic, is what stops a student with one 16 GB GPU from
fine-tuning anything beyond ~1B parameters.

**MeZO** (Memory-efficient Zeroth-Order optimiser; Malladi et al., NeurIPS 2023)
attacks this directly: it estimates the gradient from *two forward passes* along
a random direction (classical SPSA, Spall 1992), updates the weights in place,
and regenerates the random direction from a stored seed instead of storing it.
Its memory footprint is the inference footprint. The paper's surprising claim is
not that this is *possible* — zeroth-order optimisation is decades old and was
believed hopeless in hundreds of millions of dimensions — but that, combined
with a **prompt**, it fine-tunes billion-parameter models nearly as well as Adam.

This project asks a concrete, checkable question:

> On a single 16 GB GPU, with the paper's own model (RoBERTa-large, 355M),
> task (SST-2, 16 examples per class), prompt and hyper-parameters, does MeZO
> (i) beat zero-shot prompting and linear probing, (ii) come close to full
> fine-tuning with backprop, (iii) collapse without the prompt, and (iv) use
> about as little memory as inference?

Beyond reproducing the numbers we add three analyses that are not in the paper:
a measurement of how accurate one SPSA estimate actually is (relative error vs
ε in fp32 and fp16; cosine to the true gradient vs number of directions), an
error analysis of what MeZO gets wrong on SST-2 (negation, contrast, length),
and a demonstration that a whole MeZO fine-tuning run can be stored as a few
hundred kilobytes of (seed, scalar) pairs and replayed bit-exactly.

**Report structure.** §2 explains the NLP concepts the method depends on, §3
summarises the paper, §4 describes our set-up and what we scaled down, §5 gives
the results next to the paper's, §6 analyses them (including errors on real
test sentences), §7 lists limitations and §8 concludes.
