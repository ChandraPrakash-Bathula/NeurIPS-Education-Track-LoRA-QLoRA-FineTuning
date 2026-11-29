---
title: Fine-Tuning Laboratory
emoji: 🔬
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
---

# Interactive Fine-Tuning Laboratory

**Accepted at NeurIPS 2026, Education Track.**
[Paper (OpenReview)](https://openreview.net/forum?id=doKkjRT1wm) ·
[NeurIPS 2026 page](https://neurips.cc/virtual/2026/loc/sydney/180242) ·
[Code, data and slides (GitHub)](https://github.com/ChandraPrakash-Bathula/FineTuning)

A four-part lesson built on eleven real fine-tuning runs of
`Qwen/Qwen2.5-7B-Instruct` on WikiSQL, comparing full fine-tuning with LoRA and
QLoRA at ranks 4 to 64.

1. **Why fine-tune.** What the base model does not know, and what training every
   weight costs.
2. **LoRA.** The families of parameter-efficient fine-tuning, then ΔW = BA stepped
   through on a real attention matrix.
3. **QLoRA.** A primer on quantisation, NF4, and the memory arithmetic checked
   against measurement.
4. **Playground.** Replay all eleven runs, test whether an accuracy gap is real with
   paired tests (McNemar, paired bootstrap, Holm correction), and inspect 1,000
   recorded predictions scored by execution.

Every number comes from a recorded artifact or explicit arithmetic and is labelled
as measured, calculated or recorded. Nothing on this page trains a model. To run
the experiment yourself, `notebooks/mini_lab.ipynb` in the GitHub repository
fine-tunes Qwen2.5-0.5B with LoRA on a free Colab T4.

The results describe one model, one task, one seed per variant and one learning
rate per method; they are evidence about this setup, not general rules.
