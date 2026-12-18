# Transformer for English→Japanese Translation

> Course project from **Multimodal Intelligent System Design (MISD)**, The University of Tokyo, School of Engineering (Fall 2026), done during my exchange from INSA Lyon.
>
> **What is in this repository:** my report and my results. The assignment's starter code, tests and data pipeline were provided by the course and are **not** published here. The missing components were coded with heavy help from AI coding assistants; my own work was mainly running the experiments, designing the ablations, analysing the results and writing the report.

## Summary
An encoder–decoder Transformer written in plain PyTorch (no model libraries), trained for English→Japanese machine translation on my own laptop GPU (RTX 3060, 6 GB).

**Components completed in the course framework:** scaled dot-product and multi-head attention, causal and padding masks, **RoPE** (rotary position embeddings), **RMSNorm**, **SwiGLU** feed-forward, pre-norm encoder/decoder layers, the full model and greedy decoding. All 32 unit tests of the course pass.

## Results
| Model | Parameters | Test BLEU | Test chrF |
|---|---|---|---|
| Base (6+6 layers, d_model 512, 20 epochs) | 51.9M | **27.37** | **30.84** |
| 10 epochs, with RoPE | 51.9M | 27.13 | 30.88 |
| 10 epochs, **without RoPE** (ablation) | 51.9M | 23.30 | 27.22 |

## Experiment: what happens without positional information?
I added a `--no-rope` option and retrained the model without any position encoding.
- Removing RoPE costs **3.8 BLEU** and 3.7 chrF; outputs stay fluent but sentence structure breaks.
- With hand-made probe sentences, the model without RoPE gives **the same translation** to "The mouse runs from the cat", "The cat runs from the mouse" and the scrambled "The cat mouse runs the from": without positions, the encoder treats the sentence as a bag of words — exactly as predicted before training.

The report also covers why the validation loss rises while BLEU keeps improving (over-confidence), the cost of greedy decoding vs a KV cache, greedy vs beam search, and the proof that RoPE scores depend only on relative positions.

## Report
📄 [`Assignment1_Report.pdf`](Assignment1_Report.pdf)

**Skills:** PyTorch · Transformer architecture · attention · RoPE · machine translation · BLEU/chrF evaluation · ablation study

---
Liam Le Touzé — final-year Computer Science engineering student, INSA Lyon · exchange student, The University of Tokyo
