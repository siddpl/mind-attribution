# Refusal-direction instruction sets

Samples of the harmful / harmless instruction splits from Arditi et al. (2024),
*Refusal in Language Models Is Mediated by a Single Direction*
(https://arxiv.org/abs/2406.11717), repo https://github.com/andyrdt/refusal_direction
(`dataset/splits/`, Apache-2.0). Harmful instructions come from AdvBench, MaliciousInstruct,
TDC2023 and HarmBench; harmless ones from Alpaca.

Sampled with the same procedure as their `pipeline/run_pipeline.py::load_and_sample_datasets`:
`random.seed(42)`, then `random.sample` of 128 harmful-train, 128 harmless-train,
32 harmful-val, 32 harmless-val instructions, in that order. Instructions only.

Used by `scripts/run_e3_refusal.py` (E3, 2026-12-14) to extract gemma-2-2b-it's refusal
direction. The harmful prompts are only run through the model to read activations and the
probability of the first reply token; no harmful completions are generated.
