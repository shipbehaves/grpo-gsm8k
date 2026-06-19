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

## Reproducibility

`uv` + `uv.lock` pin every dependency. Seeds fixed. Artifacts pushed to the Hub.

## Status

Scaffolded. Running the GRPO smoke.
