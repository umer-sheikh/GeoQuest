"""Query/value embeddings with Qwen3-Embedding-0.6B (last-token pooling, L2-normalised)."""
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .common import EMB_MODEL

_TASK = "Instruct: Represent this remote-sensing question or phrase for similarity search\nQuery: "


class Embedder:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(EMB_MODEL, padding_side="left")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(EMB_MODEL, torch_dtype=dtype).to(self.device).eval()

    @torch.no_grad()
    def __call__(self, texts, batch=128, instruct=True):
        out = []
        for i in range(0, len(texts), batch):
            chunk = [(_TASK + t) if instruct else t for t in texts[i:i + batch]]
            enc = self.tok(chunk, padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
            h = self.model(**enc).last_hidden_state[:, -1]
            h = torch.nn.functional.normalize(h.float(), dim=-1)
            out.append(h.cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1024), dtype=np.float32)
