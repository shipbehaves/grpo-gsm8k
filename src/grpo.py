# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch", "transformers==5.12.1", "trl==1.6.0", "peft==0.19.1",
#   "datasets", "accelerate", "huggingface_hub", "hf_transfer", "vllm",
# ]
# ///
"""
grpo.py - GRPO + RLVR on GSM8K: a verifiable correctness reward, reasoning learned by RL.

No reward model and no value model: the reward is ground truth (is the final number correct?), and
GRPO uses the group-average reward as the baseline (beta=0 -> no KL, no reference model). Two reward
functions: correctness (1.0 if the extracted answer matches gold) + a small format bonus for emitting
a parseable '#### <number>'. Reports GSM8K test accuracy before vs after, and mean completion length
(reasoning tends to lengthen as accuracy rises).

Run (GPU):  hf jobs uv run src/grpo.py --flavor a100-large --secrets HF_TOKEN \
              --env MODEL=Qwen/Qwen2.5-1.5B-Instruct --env OUTPUT_REPO=yavuz-ai/qwen2.5-1.5b-grpo-gsm8k
Smoke: tiny MODEL + small N/MAX_STEPS/NUM_GENERATIONS, see __main__.
"""
import os
import re

os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")   # HF Jobs image has no nvcc -> avoid flashinfer JIT
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
N_TRAIN = int(os.environ.get("N_TRAIN", "4000"))
N_EVAL = int(os.environ.get("N_EVAL", "300"))
MAX_STEPS = int(os.environ.get("MAX_STEPS", "-1"))
NUM_GEN = int(os.environ.get("NUM_GENERATIONS", "8"))
BATCH = int(os.environ.get("BATCH", "8"))
MAX_COMPLETION = int(os.environ.get("MAX_COMPLETION", "512"))
OUTPUT_REPO = os.environ.get("OUTPUT_REPO", "")
USE_VLLM = os.environ.get("USE_VLLM", "1") == "1"   # vLLM-accelerated rollouts; off for tiny box smokes
SEED = int(os.environ.get("SEED", "42"))
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.bfloat16 if DEVICE == "cuda" else None

SYSTEM = "Solve the problem. Reason step by step, then give the final answer on its own line as: #### <number>"


def extract_num(text):
    if text is None:
        return None
    m = re.search(r"####\s*\$?(-?[\d,]+(?:\.\d+)?)", text)
    s = m.group(1) if m else None
    if s is None:
        nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
        s = nums[-1] if nums else None
    if s is None:
        return None
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def _ctext(c):
    return c if isinstance(c, str) else c[-1]["content"]


def correctness_reward(prompts, completions, answer, **kwargs):
    out = []
    for c, a in zip(completions, answer):
        p = extract_num(_ctext(c))
        out.append(1.0 if (p is not None and a is not None and abs(p - a) < 1e-4) else 0.0)
    return out


def format_reward(prompts, completions, **kwargs):
    return [0.2 if re.search(r"####\s*\$?-?[\d,]", _ctext(c)) else 0.0 for c in completions]


@torch.no_grad()
def eval_gsm8k(model, tok, rows, max_new=512):
    model.eval()
    correct, lengths = 0, []
    for row in rows:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["question"]}]
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        gen = out[0, enc["input_ids"].shape[1]:]
        txt = tok.decode(gen, skip_special_tokens=True)
        correct += int(extract_num(txt) is not None and abs((extract_num(txt) or 1e9) - extract_num(row["answer"])) < 1e-4)
        lengths.append(int(gen.shape[0]))
    return correct / len(rows), sum(lengths) / len(lengths)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train = load_dataset("openai/gsm8k", "main", split=f"train[:{N_TRAIN}]").map(
        lambda r: {"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}],
                   "answer": extract_num(r["answer"])},
        remove_columns=["question"])
    eval_rows = load_dataset("openai/gsm8k", "main", split=f"test[:{N_EVAL}]")
    print(f"model={MODEL} train={len(train)} eval={len(eval_rows)} num_gen={NUM_GEN} device={DEVICE}")

    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=DT).to(DEVICE)
    acc_b, len_b = eval_gsm8k(model, tok, eval_rows)
    print(f"BEFORE  gsm8k_acc={acc_b:.3f}  mean_gen_len={len_b:.0f}")

    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM", target_modules="all-linear")
    cfg = GRPOConfig(
        output_dir="out/grpo", num_generations=NUM_GEN, per_device_train_batch_size=BATCH,
        gradient_accumulation_steps=1, max_completion_length=MAX_COMPLETION, temperature=1.0,
        beta=0.0, learning_rate=1e-6, num_train_epochs=1, max_steps=MAX_STEPS,
        logging_steps=2, save_strategy="no", report_to="none",
        use_vllm=(USE_VLLM and DEVICE == "cuda"), vllm_mode="colocate", vllm_gpu_memory_utilization=0.3,
        bf16=(DEVICE == "cuda"), gradient_checkpointing=(DEVICE == "cuda"), seed=SEED,
    )
    trainer = GRPOTrainer(model=model, reward_funcs=[correctness_reward, format_reward],
                          args=cfg, train_dataset=train, processing_class=tok, peft_config=lora)
    trainer.train()

    acc_a, len_a = eval_gsm8k(trainer.model, tok, eval_rows)
    print(f"AFTER   gsm8k_acc={acc_a:.3f}  mean_gen_len={len_a:.0f}")
    print(f"DELTA   acc {acc_a - acc_b:+.3f}   gen_len {len_a - len_b:+.0f}")
    print("RESULTS " + str({"acc_before": round(acc_b, 4), "acc_after": round(acc_a, 4),
                            "len_before": round(len_b, 1), "len_after": round(len_a, 1), "n_eval": len(eval_rows)}))

    if OUTPUT_REPO:
        trainer.save_model("out/grpo")
        trainer.push_to_hub(OUTPUT_REPO) if hasattr(trainer, "push_to_hub") else None
        print(f"pushed -> {OUTPUT_REPO}")
    print("GRPO OK")


if __name__ == "__main__":
    main()
