#!/usr/bin/env python3
from typing import List, Tuple, Optional
import re
import hashlib
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from config import CHUNK_TOKENS, CHUNK_OVERLAP, MIN_CHUNK_LEN, ENC_BATCH, Q_BLOCK, D_BLOCK

def chunk_text(text: str, chunk_tokens: int = CHUNK_TOKENS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    toks = text.split()
    if len(toks) <= chunk_tokens:
        return [" ".join(toks)]
    out, step = [], max(1, chunk_tokens - overlap)
    for i in range(0, len(toks), step):
        piece = toks[i:i+chunk_tokens]
        if len(piece) < max(30, int(0.3 * chunk_tokens)):
            break
        out.append(" ".join(piece))
    return out

def dedup_chunks(chunks: List[str]) -> List[str]:
    seen, out = set(), []
    for ch in chunks:
        h = hashlib.sha1(re.sub(r"\s+", " ", ch.lower()).encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            out.append(ch)
    return out

def build_corpus_chunks(pages_text: List[str]) -> List[str]:
    chunks: List[str] = []
    for t in pages_text:
        for ch in chunk_text(t):
            if len(ch.split()) >= MIN_CHUNK_LEN:
                chunks.append(ch)
    return dedup_chunks(chunks)

def embed_chunks(model: SentenceTransformer, chunks: List[str]):
    if not chunks:
        return None
    return model.encode(
        chunks,
        batch_size=ENC_BATCH,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

@torch.no_grad()
def blockwise_max_cosine_with_index(q_emb: torch.Tensor, d_emb: torch.Tensor,
                                    q_block: int = Q_BLOCK, d_block: int = D_BLOCK) -> Tuple[torch.Tensor, torch.Tensor]:
    if q_emb is None or d_emb is None or q_emb.numel() == 0 or d_emb.numel() == 0:
        Nq = 0 if q_emb is None else q_emb.size(0)
        device = "cpu"
        if q_emb is not None:
            device = q_emb.device
        return torch.full((Nq,), float("nan"), device=device), torch.full((Nq,), -1, dtype=torch.long, device=device)

    device = q_emb.device
    Nq, Nd = q_emb.size(0), d_emb.size(0)
    max_vals = torch.full((Nq,), -1e9, device=device, dtype=torch.float32)
    argmax_idx = torch.full((Nq,), -1, device=device, dtype=torch.long)

    for i in range(0, Nq, q_block):
        q = q_emb[i:i+q_block]
        local_max = torch.full((q.size(0),), -1e9, device=device, dtype=torch.float32)
        local_idx = torch.full((q.size(0),), -1, device=device, dtype=torch.long)
        for j in range(0, Nd, d_block):
            d = d_emb[j:j+d_block]
            sims = torch.matmul(q, d.T)
            vals, idxs = sims.max(dim=1)
            take = vals > local_max
            local_max = torch.where(take, vals, local_max)
            local_idx = torch.where(take, idxs + j, local_idx)
        take = local_max > max_vals[i:i+q_block]
        max_vals[i:i+q_block] = torch.where(take, local_max, max_vals[i:i+q_block])
        argmax_idx[i:i+q_block] = torch.where(take, local_idx, argmax_idx[i:i+q_block])

    return max_vals, argmax_idx
