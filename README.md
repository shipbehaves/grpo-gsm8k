# grpo-gsm8k

GRPO + RLVR (the DeepSeek-R1 / TinyZero recipe) on GSM8K math. The reward is verifiable ground truth
(is the final answer correct?), so there is no reward model to hack and no value model to hold in
memory. GRPO samples a group of answers per question and uses the group's average reward as the
baseline.

## Method

Sample a group of answers per question; reward = correctness (final number matches gold) + a small
format bonus. Advantage = reward minus the group mean; beta = 0 (no KL, no reference model).

## Plan (small steps)

1. **smoke** (free, single 8 GB GPU, e.g. RTX 4070): the GRPO loop + the verifiable reward run end to
   end on a 0.5B model.
2. **train**: GRPO on GSM8K, Qwen2.5-1.5B-Instruct.
3. **eval**: GSM8K test accuracy before vs after, plus mean reasoning length.

## Result

Qwen2.5-1.5B-Instruct, GSM8K, group size 8, beta 0 (verifiable reward only), 400 steps, 200 held-out
test questions.

| | GSM8K accuracy | mean reasoning length |
|---|---|---|
| before | 0.655 | 281 |
| after | **0.665** | 291 |

A small lift (+1 pt, within noise at n=200) with reasoning length nudging up. The loop is correct and
the reward is un-hackable ground truth; the gain is small for two reasons worth more than the number:

### The findings (the substance)

1. **GRPO is unusable without vLLM rollouts.** Vanilla `transformers.generate` ran at ~72 s/step
   (an 8-hour projection; cancelled). `GRPOConfig(use_vllm=True, vllm_mode="colocate")` dropped it to
   ~2 s/step (~30x). For any online RL with sampling, the inference backend is the whole ballgame.
2. **Headroom + run-length govern the gain.** An already-strong Instruct model on GSM8K (65.5%) has
   little to add in a short run. The R1-Zero "reasoning emerges" curve comes from a **base** model
   (more latent reasoning to surface) run far longer. Full teardown in [`NOTES.md`](./NOTES.md).

Model: [yavuz-ai/qwen2.5-1.5b-grpo-gsm8k](https://huggingface.co/yavuz-ai/qwen2.5-1.5b-grpo-gsm8k).

## Reproducibility

`uv` + `uv.lock` pin every dependency. Seeds fixed. Artifacts pushed to the Hub.

```
hf jobs uv run src/grpo.py --flavor a100-large --secrets HF_TOKEN --env MODEL=Qwen/Qwen2.5-1.5B-Instruct --env USE_VLLM=1 --env OUTPUT_REPO=<repo>
```

## Status

Complete: GRPO + RLVR loop built and run (vLLM-accelerated), GSM8K accuracy + reasoning length
measured before vs after, findings written up. Model on the Hub under `yavuz-ai/`.
