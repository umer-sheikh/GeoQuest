"""Merge a GRPO LoRA adapter into its base model so it can be served and evaluated like any model.

    python rl/merge_adapter.py <adapter dir> <output dir> [--base MBZUAI/OpenEarthAgent]
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter")
    ap.add_argument("out")
    ap.add_argument("--base", default="MBZUAI/OpenEarthAgent")
    a = ap.parse_args()
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.save_pretrained(a.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
