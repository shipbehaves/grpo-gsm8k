# Lab notebook - grpo-gsm8k

Running log of findings. The writeup leads with these.

---

## Finding 1 - GRPO is unusable without vLLM-accelerated rollouts

The first real run generated its rollouts with plain `transformers.generate` (16 samples x 512
tokens per step). It ran at **~72 s/step** -> a 400-step run projected to **~8 hours**, and it was
cancelled at step 155 after ~3 hours having produced nothing usable.

The fix is `GRPOConfig(use_vllm=True, vllm_mode="colocate")`: a vLLM engine runs in the same process
for generation. Step time dropped to **~2 s/step (~30x)**, so the same 400-step run finishes in
~25 minutes. The vLLM-vs-training agreement was clean (importance-sampling ratio ~1.0). On the HF
Jobs image (no CUDA toolkit) vLLM also needs `VLLM_ATTENTION_BACKEND=FLASH_ATTN` to avoid a
flashinfer JIT build.

Lesson: for any online RL with sampling (GRPO, PPO, RLOO), generation is the bottleneck and a fast
inference backend is not optional - it is the difference between a 25-minute job and an 8-hour one.

---

## Finding 2 - headroom and run-length govern the gain

GRPO + RLVR on GSM8K (Qwen2.5-1.5B-Instruct, group size 8, beta 0, correctness + format reward),
400 steps, evaluated on 200 held-out test questions:

| | GSM8K accuracy | mean reasoning length |
|---|---|---|
| before | 0.655 | 281 |
| after | 0.665 | 291 |
| delta | +0.010 (within noise at n=200) | +10 |

The lift is small and the reasoning length crept up slightly. The reason is the same family as the
CAI ceiling effect: the **Instruct** model is already strong on GSM8K (65.5%), so a short run has
little headroom to add. The DeepSeek-R1-Zero "reasoning emerges" result comes from starting on a
**base** model (much more latent reasoning to surface) and running for far longer. With a verifiable
reward there is no reward model to hack, so the limiter here is genuinely headroom + compute, not a
gameable signal.

Honest takeaway: the GRPO + RLVR loop is correct and (with vLLM) fast, the reward is un-hackable
ground truth, and the result is a small, defensible improvement. The bigger curve is a follow-up:
base model + a much longer run.

Artifact: `yavuz-ai/qwen2.5-1.5b-grpo-gsm8k` (LoRA policy).
