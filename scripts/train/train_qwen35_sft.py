"""Single-GPU SFT of a Qwen3.5 backbone on OpenEarthAgent-format trajectories.

Used for the backbone study (Exp-8: Qwen3.5-9B + LoRA, Exp-9: Qwen3.5-4B full fine-tune) and for every
GeoQuest continued-SFT run (--model <Exp-8 merged model>, --data <file built by geoquest.build>).

Same data format and loss as the official scripts/train/train.py: RS_AGENT_PROMPT system prompt,
"<AGENT_PROMPT>\\n\\nQuestion: " stripped, loss only on assistant turns, max length 4096, cosine schedule,
warm-up 5 %, weight decay 0.01, effective batch 16, seed 42. Qwen3.5-specific:
- loaded with AutoModelForImageTextToText (Qwen3.5 is natively vision-language; only the text path is used)
- chat template: the no-thinking template of MBZUAI/OpenEarthAgent (same <|im_start|>/<|im_end|> tokens),
  saved into the output model so vLLM serves exactly the training format
- LoRA (default; r 64, alpha 128, dropout 0.05) on every language-model linear layer, including the
  Gated-DeltaNet projections, lr 1e-4; merged into the base after training
- --full: full fine-tune (4B), lr 2e-5, vision tower frozen, 8-bit AdamW; --freeze_embed also freezes the
  tied embedding / lm_head so it fits in 32 GB
- the loss applies lm_head only to trained positions, in recomputed chunks of 512 tokens (same value;
  the 248k-token vocabulary would not fit in memory otherwise)
"""
import argparse
import json
import os
import shutil
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoTokenizer, Trainer, TrainingArguments, set_seed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tool_server.tf_eval.utils.rs_agent_prompt import RS_AGENT_PROMPT  # noqa: E402

PREFIX = "<AGENT_PROMPT>\n\nQuestion: "
LORA_TARGETS = (r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj"
                r"|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|in_proj_qkvz|in_proj_ba|out_proj)")


def to_messages(sample):
    """Official conversation -> chat messages (as scripts/train/train.py)."""
    msgs = [{"role": "system", "content": RS_AGENT_PROMPT}]
    for t in sample["conversation"]:
        msgs.append({"role": "user" if t["from"] == "human" else "assistant",
                     "content": t["value"].replace(PREFIX, "")})
    return msgs


def encode(tok, msgs, max_len):
    """input_ids + labels; labels only on assistant turns (as train_on_responses_only in train.py)."""
    ids = tok(tok.apply_chat_template(msgs, tokenize=False), add_special_tokens=False)["input_ids"]
    a_start = tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    u_start = tok("<|im_start|>user\n", add_special_tokens=False)["input_ids"]
    labels, train, i = [-100] * len(ids), False, 0
    while i < len(ids):
        if ids[i:i + len(a_start)] == a_start:
            i += len(a_start)
            train = True
            continue
        if ids[i:i + len(u_start)] == u_start:
            train = False
        if train:
            labels[i] = ids[i]
        i += 1
    return {"input_ids": ids[:max_len], "labels": labels[:max_len]}


def make_collate(pad_id):
    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id)
        lab = torch.full((len(batch), n), -100)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for k, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[k, :L] = torch.tensor(b["input_ids"])
            lab[k, :L] = torch.tensor(b["labels"])
            att[k, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
    return collate


def _ce_sum(head, h, t):
    return torch.nn.functional.cross_entropy(head(h).float(), t, reduction="sum")


class SelectiveLossTrainer(Trainer):
    """Cross-entropy on trained positions only, lm_head applied in recomputed chunks of 512 tokens."""

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        core = model.base_model.model if hasattr(model, "peft_config") else model  # unwrap LoRA
        hidden = core.model.language_model(input_ids=inputs["input_ids"],
                                           attention_mask=inputs["attention_mask"]).last_hidden_state
        tgt = labels[:, 1:]
        mask = tgt != -100
        h, t = hidden[:, :-1][mask], tgt[mask]
        loss = sum(torch.utils.checkpoint.checkpoint(_ce_sum, core.lm_head, h[i:i + 512], t[i:i + 512],
                                                     use_reentrant=False)
                   for i in range(0, h.shape[0], 512))
        loss = loss / (num_items_in_batch if num_items_in_batch is not None else mask.sum())
        return (loss, None) if return_outputs else loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3.5-9B", help="base model (local path or HF id)")
    ap.add_argument("--template_from", default="MBZUAI/OpenEarthAgent")
    ap.add_argument("--data", default="data/train.json")
    ap.add_argument("--out", default="checkpoints/sft/qwen35_9b_lora", help="trainer checkpoints / adapter")
    ap.add_argument("--final", default="models/OpenEarthAgent-qwen35-9b", help="merged output model")
    ap.add_argument("--full", action="store_true", help="full fine-tune instead of LoRA")
    ap.add_argument("--freeze_embed", action="store_true", help="--full: freeze the tied embedding / lm_head")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--max_len", type=int, default=4096)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--save_steps", type=int, default=100)
    ap.add_argument("--max_samples", type=int, default=0, help="smoke test: use only the first N samples")
    ap.add_argument("--max_steps", type=int, default=-1, help="smoke test: stop after N steps")
    args = ap.parse_args()
    set_seed(42)

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.chat_template = AutoTokenizer.from_pretrained(args.template_from).chat_template  # no-thinking template
    data = json.load(open(args.data))[:args.max_samples or None]
    items = [encode(tok, to_messages(s), args.max_len) for s in data]
    print(f"samples {len(items)}, truncated {sum(len(x['input_ids']) >= args.max_len for x in items)}", flush=True)

    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16).cuda()
    model.config.use_cache = False
    if args.full:
        for p in model.model.visual.parameters():  # text-only use: keep the vision tower as released
            p.requires_grad = False
        if args.freeze_embed:
            model.get_input_embeddings().weight.requires_grad = False
        print(f"trainable params {sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)
    else:
        model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                                                 target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
        model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=args.out, seed=42, learning_rate=args.lr, lr_scheduler_type="cosine",
        per_device_train_batch_size=1, gradient_accumulation_steps=args.grad_accum,
        warmup_steps=0.05,  # < 1 = ratio (transformers 5 removed warmup_ratio)
        weight_decay=0.01, num_train_epochs=args.epochs, max_steps=args.max_steps,
        optim="adamw_bnb_8bit" if args.full else "adamw_torch", bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10, train_sampling_strategy="group_by_length", save_strategy="steps",
        save_steps=args.save_steps, save_total_limit=2, report_to=[], logging_first_step=True,
        disable_tqdm=True, remove_unused_columns=False, dataloader_num_workers=2,
    )
    trainer = SelectiveLossTrainer(model=model, args=targs, train_dataset=items,
                                   data_collator=make_collate(tok.pad_token_id))
    ckpts = sorted((d for d in os.listdir(args.out) if d.startswith("checkpoint-")),
                   key=lambda d: int(d.split("-")[1])) if os.path.isdir(args.out) else []
    trainer.train(resume_from_checkpoint=os.path.join(args.out, ckpts[-1]) if ckpts else None)

    if args.full:
        merged = model
    else:
        model.save_pretrained(os.path.join(args.out, "adapter_final"))
        merged = model.merge_and_unload()  # LoRA merged into the base weights
    merged.config.use_cache = True
    os.makedirs(args.final, exist_ok=True)
    merged.save_pretrained(args.final, safe_serialization=True)
    tok.save_pretrained(args.final)
    with open(os.path.join(args.final, "chat_template.jinja"), "w") as f:  # replaces Qwen3.5's thinking template
        f.write(tok.chat_template)
    for f in ("preprocessor_config.json", "video_preprocessor_config.json"):  # needed by vLLM to load the VL model
        src = os.path.join(args.model, f)
        if os.path.exists(src):
            shutil.copy(src, args.final)
    print("saved", args.final, flush=True)


if __name__ == "__main__":
    main()
