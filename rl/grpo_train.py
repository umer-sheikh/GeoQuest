"""Multi-turn GRPO for OpenEarthAgent-4B in the replay environment (one GPU).

Per step: vLLM (child process, sleep mode + runtime LoRA) plays G rollouts for each of P prompts
in rl/replay_env.py -> reward per episode -> vLLM sleeps -> one policy-gradient update of the
LoRA adapter in this process -> the new adapter is loaded into vLLM for the next step.
  reward     judge score of the final answer (rl/reward.py); generation tasks: official Gen. rule 0/1
  advantage  A_i = (r_i - mean(group)) / (std(group) + 1e-4); groups with equal rewards are skipped
  loss       -sum_tokens(A * log pi(token)) / #assistant tokens (token level, as DAPO). Each batch is
             used for exactly one step (on-policy), so the PPO ratio is 1 and needs no clipping.
Only assistant tokens are trained; system prompt, question and observations are masked.
Exp-3 options (both off by default):
  cache-hit reward  R = R_ans + hit_coef * served/calls * (1 if R_ans >= 0.5 else hit_gate)
  KL to SFT model   + kl_coef * k3(pi_theta || pi_SFT) per assistant token; pi_SFT = same model, LoRA disabled
"""
import argparse
import asyncio
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from rl.replay_env import Episode, is_generative, label_of  # noqa: E402
from rl.reward import judge_score  # noqa: E402

ROPE_THETA = 5_000_000  # same override as scripts/eval/final_eval.sh


class VLLMServer:
    """vLLM OpenAI server on the training GPU; sleeps (frees its memory) during the update."""

    def __init__(self, model, port, util, lora_rank, logfile):
        self.base = f"http://127.0.0.1:{port}"
        env = dict(os.environ, VLLM_SERVER_DEV_MODE="1", VLLM_ALLOW_RUNTIME_LORA_UPDATING="True")
        cmd = [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", model, "--port", str(port),
               "--max-model-len", "8192", "--gpu-memory-utilization", str(util),
               "--hf-overrides", json.dumps({"rope_theta": ROPE_THETA}),
               "--enable-lora", "--max-lora-rank", str(lora_rank), "--max-loras", "1",
               "--enable-sleep-mode", "--served-model-name", "base"]
        self.proc = subprocess.Popen(cmd, env=env, stdout=open(logfile, "a"), stderr=subprocess.STDOUT,
                                     start_new_session=True)
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM exited, see {logfile}")
            try:
                if requests.get(self.base + "/health", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(2)
        self.lora, self.asleep = None, False

    def sleep(self):
        if not self.asleep:
            requests.post(self.base + "/sleep", params={"level": 1}, timeout=600).raise_for_status()
            self.asleep = True

    def wake(self):
        if self.asleep:
            requests.post(self.base + "/wake_up", timeout=600).raise_for_status()
            self.asleep = False

    def set_lora(self, name, path):
        if self.lora:
            requests.post(self.base + "/v1/unload_lora_adapter", json={"lora_name": self.lora}, timeout=600)
        requests.post(self.base + "/v1/load_lora_adapter", json={"lora_name": name, "lora_path": path},
                      timeout=600).raise_for_status()
        self.lora = name

    def stop(self):
        os.killpg(self.proc.pid, signal.SIGTERM)


# ---------------------------------------------------------------- rollouts and rewards
async def run_episode(client, model_name, sample, args):
    ep = Episode(sample)
    while not ep.done:
        try:
            r = await client.chat.completions.create(
                model=model_name, messages=ep.messages, max_tokens=args.max_turn_tokens,
                temperature=args.temperature, top_p=1.0)
        except Exception:  # context overflow or server error: the episode ends without an answer
            break
        ep.step((r.choices[0].message.content or "").strip())
    return ep


async def rollouts(batch, model_name, args, base_url):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url=base_url + "/v1", api_key="EMPTY", timeout=600)
    sem = asyncio.Semaphore(args.concurrency)

    async def one(s):
        async with sem:
            return await run_episode(client, model_name, s, args)
    return await asyncio.gather(*(one(s) for s in batch for _ in range(args.group_size)))


def reward(ep, args):
    if is_generative(ep.sample):
        r = float(ep.gen_success())
    else:
        r = judge_score(ep.question, label_of(ep.sample), ep.answer)
    # Exp-3: bonus for calls the reference would make (served by the cache), halved for a wrong answer
    hits = ep.served() / len(ep.tool_calls) if ep.tool_calls else 0.0
    return r + args.hit_coef * hits * (1.0 if r >= 0.5 else args.hit_gate)


# ---------------------------------------------------------------- policy update
def build_sequence(tok, messages):
    """Token ids of the conversation + 0/1 mask over assistant tokens (content + <|im_end|>)."""
    text = tok.apply_chat_template(messages, tokenize=False)
    spans = []
    for k, m in enumerate(messages):
        if m["role"] == "assistant":
            start = len(tok.apply_chat_template(messages[:k], tokenize=False, add_generation_prompt=True))
            spans.append((start, start + len(m["content"]) + len("<|im_end|>")))
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    mask = [int(any(s <= a and b <= e and b > a for s, e in spans)) for a, b in enc["offset_mapping"]]
    return enc["input_ids"], mask


def token_logprobs(model, ids, mask):
    """log pi(token) at the masked positions (lm_head only on those positions to save memory)."""
    input_ids = torch.tensor([ids], device="cuda")
    h = model.base_model.model.model(input_ids=input_ids).last_hidden_state[0, :-1]
    sel = torch.tensor(mask[1:], device="cuda", dtype=torch.bool)
    logits = model.base_model.model.lm_head(h[sel]).float()
    return torch.log_softmax(logits, -1).gather(-1, input_ids[0, 1:][sel].unsqueeze(-1)).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="rl/prompts/exp1_train300.json")
    ap.add_argument("--model", default="MBZUAI/OpenEarthAgent")
    ap.add_argument("--out", default="checkpoints/rl/exp1")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--prompts_per_step", type=int, default=8)
    ap.add_argument("--group_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--lora_r", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max_turn_tokens", type=int, default=256)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--vllm_util", type=float, default=0.55)
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hit_coef", type=float, default=0.0, help="Exp-3: weight of the cache-hit reward")
    ap.add_argument("--hit_gate", type=float, default=0.5, help="Exp-3: hit term multiplier when R_ans < 0.5")
    ap.add_argument("--kl_coef", type=float, default=0.0, help="Exp-3: weight of KL(policy || SFT model)")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    metrics_f = open(os.path.join(args.out, "metrics.jsonl"), "a")
    data = json.load(open(args.data))
    steps_per_epoch = math.ceil(len(data) / args.prompts_per_step)

    # policy first, so vLLM sizes its memory pool from what is left
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    cfg = AutoConfig.from_pretrained(args.model)
    cfg.rope_theta = ROPE_THETA
    model = AutoModelForCausalLM.from_pretrained(args.model, config=cfg, torch_dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"],
                                             task_type="CAUSAL_LM"))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))

    server = VLLMServer(args.model, args.port, args.vllm_util, args.lora_r, os.path.join(args.out, "vllm.log"))
    adapter_dir = os.path.abspath(os.path.join(args.out, "adapter_current"))
    pool = ThreadPoolExecutor(16)  # parallel judge calls
    try:
        step = 0
        for epoch in range(args.epochs):
            order = random.Random(args.seed + epoch).sample(range(len(data)), len(data))
            for b in range(steps_per_epoch):
                t0 = time.time()
                batch = [data[i] for i in order[b * args.prompts_per_step:(b + 1) * args.prompts_per_step]]

                # ---- rollouts with the current policy (step 0: LoRA B = 0, i.e. the base model)
                server.wake()
                name = "base" if step == 0 else f"policy_{step}"
                if step:
                    server.set_lora(name, adapter_dir)
                eps = asyncio.run(rollouts(batch, name, args, server.base))
                r = list(pool.map(lambda ep: reward(ep, args), eps))
                server.sleep()

                # ---- group-relative advantages
                G, adv, zero_groups = args.group_size, [], 0
                for g in range(len(batch)):
                    rs = r[g * G:(g + 1) * G]
                    mu = sum(rs) / G
                    sd = (sum((x - mu) ** 2 for x in rs) / G) ** 0.5
                    zero_groups += sd < 1e-6
                    adv += [0.0] * G if sd < 1e-6 else [(x - mu) / (sd + 1e-4) for x in rs]

                # ---- one policy-gradient step over all episodes with a non-zero advantage
                model.train()
                seqs = [(*build_sequence(tok, ep.messages), a) for ep, a in zip(eps, adv) if a != 0.0]
                n_tok = sum(sum(m) for _, m, _ in seqs)
                opt.zero_grad(set_to_none=True)
                for ids, mask, a in seqs:
                    lp = token_logprobs(model, ids, mask)
                    loss = -(a * lp).sum() / n_tok
                    if args.kl_coef:  # Exp-3: k3 estimator of KL(pi || pi_SFT) = exp(d) - d - 1, d = log pi_SFT - log pi
                        with torch.no_grad(), model.disable_adapter():
                            d = token_logprobs(model, ids, mask) - lp
                        loss = loss + args.kl_coef * (torch.exp(d) - d - 1.0).sum() / n_tok
                    loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item() if seqs else 0.0
                if seqs:
                    opt.step()
                sched.step()
                model.save_pretrained(adapter_dir)
                torch.cuda.empty_cache()

                m = dict(step=step + 1, epoch=epoch, reward=sum(r) / len(r), zero_std_groups=zero_groups,
                         trained_seqs=len(seqs), answered=sum(bool(e.answer) for e in eps) / len(eps),
                         calls=sum(len(e.tool_calls) for e in eps) / len(eps), grad_norm=gnorm,
                         t_step=round(time.time() - t0))
                metrics_f.write(json.dumps(m) + "\n")
                metrics_f.flush()
                print(m, flush=True)
                step += 1
        model.save_pretrained(os.path.join(args.out, "final"))
    finally:
        server.stop()


if __name__ == "__main__":
    main()
