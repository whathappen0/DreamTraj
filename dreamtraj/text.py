"""Instruction embedding for the Reader (SigLIP2 text tower, L2-normalised)."""
import numpy as np
import torch


@torch.no_grad()
def embed_instructions(texts, model="google/siglip2-base-patch16-224", device="cpu"):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    net = AutoModel.from_pretrained(model).eval().to(device)
    batch = tok([t.strip()[:300] for t in texts], padding="max_length", truncation=True, max_length=64, return_tensors="pt").to(device)
    emb = torch.nn.functional.normalize(net.get_text_features(**batch), dim=-1)
    return emb.cpu().numpy().astype(np.float32)
