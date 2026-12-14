"""Small-scale reproduction of MeZO (Malladi et al., NeurIPS 2023).

Modules
-------
data      : SST-2 loading, LM-BFF-style k-shot sampling, prompt encoding, batching
model     : prompt-based masked-LM classifier (+ plain [CLS]-head classifier for the ablation)
mezo      : the MeZO optimiser (memory-efficient zeroth-order SGD) and trajectory replay
train     : evaluation, Adam fine-tuning loop, MeZO training loop, linear probing
run       : command-line entry point that runs one experiment and writes results/
memory    : peak-GPU-memory profiler (paper Fig. 3 / Table 22)
zo_analysis : own extension - how good is the SPSA gradient estimate?
demo      : inference on new, unseen sentences
"""

__version__ = "1.0.0"
