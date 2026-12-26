"""
Genesis COXVBN — Titans-Style Neural Long-Term Memory (Test-Time Fast-Weight Memory)
Implements a real PyTorch differentiable associative neural memory inspired by
Google Research's "Titans: Learning to Memorize at Test Time":
  - 2-layer SwiGLU MLP neural memory network M_theta(k) -> v
  - Surprise-gated online test-time weight updates:
      L_t = || M_theta(k_t) - v_t ||_2^2
      S_t = eta * S_{t-1} - alpha * grad_theta(L_t)     (surprise momentum)
      theta_t = (1 - decay) * theta_{t-1} + S_t         (adaptive forgetting gate)
  - Hybrid associative retrieval combining neural prediction alignment + cosine similarity
  - 100% standalone & non-breaking: works with Genesis hidden states OR fast local n-gram
    semantic projections on CPU/GPU, and persists cleanly to disk (`neural_memory.pt`).
"""
from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def text_to_vector(text: str, dim: int = 128) -> torch.Tensor:
    """
    Deterministic lightweight multilingual (ZH/EN/Code) character + word n-gram hashed
    semantic projection into R^dim (L2-normalized). Allows associative recall across
    paraphrases on pure CPU without requiring any third-party embedding model!
    """
    s = (text or "").strip().lower()
    vec = torch.zeros(dim, dtype=torch.float32)
    if not s:
        return vec
    # Character unigrams, bigrams, trigrams (works seamlessly for Chinese & English!)
    feats: List[Tuple[str, float]] = []
    for n, w in ((1, 0.5), (2, 1.0), (3, 1.2)):
        if len(s) >= n:
            for i in range(len(s) - n + 1):
                gram = s[i : i + n]
                if gram.strip():
                    feats.append((f"c{n}:{gram}", w))
    for tok in s.split():
        if tok:
            feats.append((f"w:{tok}", 1.5))

    for feat, weight in feats:
        h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = vec.norm(p=2)
    if norm > 1e-8:
        vec = vec / norm
    return vec


class _SwiGLUMemoryMLP(nn.Module):
    """Compact 2-layer SwiGLU associative neural memory: M_theta(k) -> v."""

    def __init__(self, dim: int = 128, hidden_dim: int = 256):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        # Small init so initial surprise cleanly reflects novelty
        nn.init.normal_(self.w_gate.weight, std=0.12)
        nn.init.normal_(self.w_up.weight, std=0.12)
        nn.init.normal_(self.w_down.weight, std=0.08)

    def forward(self, k: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.w_gate(k)) * self.w_up(k)
        return self.norm(k + self.w_down(h))


class TitansNeuralMemory:
    """
    Persistent Test-Time Neural Long-Term Memory Engine for Genesis COXVBN.
    Combines:
      1. Differentiable fast-weight SwiGLU memory M_theta(k) updated via surprise momentum
         and adaptive forgetting decay at test time.
      2. Episodic associative memory bank storing (key_vec, val_vec, key, value, surprise, ts)
         so retrieved memories are both neurally consolidated and human-readable.
    """

    def __init__(
        self,
        save_path: str | Path = "./genesis_neural_memory.pt",
        dim: int = 128,
        hidden_dim: int = 256,
        lr: float = 0.12,
        momentum: float = 0.70,
        forget_decay: float = 0.001,
        inner_steps: int = 8,
        max_episodes: int = 4096,
    ):
        self.save_path = Path(save_path)
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.momentum = momentum
        self.forget_decay = forget_decay
        self.inner_steps = inner_steps
        self.max_episodes = max_episodes

        torch.manual_seed(20261226)
        self.net = _SwiGLUMemoryMLP(dim=dim, hidden_dim=hidden_dim)
        self.velocity: Dict[str, torch.Tensor] = {
            name: torch.zeros_like(p) for name, p in self.net.named_parameters()
        }
        self.episodes: List[Dict[str, Any]] = []
        self.total_updates: int = 0

        if self.save_path.is_file():
            self.load()

    def _encode_pair(self, key: str, value: str, k_emb: Optional[torch.Tensor], v_emb: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        k = k_emb.detach().float().view(-1) if k_emb is not None else text_to_vector(key, self.dim)
        v = v_emb.detach().float().view(-1) if v_emb is not None else text_to_vector(f"{key} {value}", self.dim)
        k = F.normalize(k, dim=-1)
        v = F.normalize(v, dim=-1)
        return k, v

    def memorize(
        self,
        key: str,
        value: str,
        k_emb: Optional[torch.Tensor] = None,
        v_emb: Optional[torch.Tensor] = None,
        tag: str = "general",
    ) -> Dict[str, Any]:
        """
        Memorizes (key, value) at test time via surprise-gated momentum weight update.
        Returns surprise before/after consolidation so callers can see neural learning live!
        """
        key_s = (key or "").strip()
        val_s = (value or "").strip()
        if not key_s or not val_s:
            return {"ok": False, "error": "empty key or value"}

        k, v = self._encode_pair(key_s, val_s, k_emb, v_emb)
        k_b = k.unsqueeze(0)
        v_b = v.unsqueeze(0)

        # Measure initial surprise (associative cosine prediction error in [0, 2])
        with torch.no_grad():
            pred0 = F.normalize(self.net(k_b), dim=-1)
            surprise_before = float((1.0 - F.cosine_similarity(pred0, v_b)).mean().item())

        # Titans test-time fast-weight update with momentum + adaptive forgetting gate
        # Higher surprise -> stronger effective learning rate (bounded cleanly for stability)
        eff_lr = self.lr * min(2.0, max(0.35, surprise_before * 1.5))
        for _ in range(self.inner_steps):
            self.net.zero_grad(set_to_none=True)
            pred = F.normalize(self.net(k_b), dim=-1)
            loss = (1.0 - F.cosine_similarity(pred, v_b)).mean()
            loss.backward()
            with torch.no_grad():
                for name, p in self.net.named_parameters():
                    if p.grad is None:
                        continue
                    g = p.grad.clamp(-1.0, 1.0)
                    s = self.momentum * self.velocity[name] - eff_lr * g
                    self.velocity[name] = s
                    p.mul_(1.0 - self.forget_decay).add_(s)

        with torch.no_grad():
            pred1 = F.normalize(self.net(k_b), dim=-1)
            surprise_after = float((1.0 - F.cosine_similarity(pred1, v_b)).mean().item())

        self.total_updates += 1
        now = time.time()

        # Upsert episode into associative episodic bank
        updated = False
        for ep in self.episodes:
            if ep["key"] == key_s:
                ep["value"] = val_s
                ep["k_vec"] = k
                ep["v_vec"] = v
                ep["surprise"] = round(surprise_before, 6)
                ep["hits"] = ep.get("hits", 1) + 1
                ep["updated_at"] = now
                ep["tag"] = tag
                updated = True
                break
        if not updated:
            self.episodes.append(
                {
                    "key": key_s,
                    "value": val_s,
                    "k_vec": k,
                    "v_vec": v,
                    "surprise": round(surprise_before, 6),
                    "hits": 1,
                    "tag": tag,
                    "updated_at": now,
                }
            )
            if len(self.episodes) > self.max_episodes:
                # Forget lowest-salience oldest memories
                self.episodes.sort(key=lambda e: (e.get("hits", 1) * (1.0 + e.get("surprise", 0.0)), e.get("updated_at", 0.0)), reverse=True)
                self.episodes = self.episodes[: self.max_episodes]

        self.save()
        return {
            "ok": True,
            "key": key_s,
            "value": val_s,
            "surprise_before": round(surprise_before, 6),
            "surprise_after": round(surprise_after, 6),
            "consolidation_gain": round(surprise_before - surprise_after, 6),
            "total_episodes": len(self.episodes),
            "total_neural_updates": self.total_updates,
        }

    @torch.no_grad()
    def recall(self, query: str, top_k: int = 3, q_emb: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        """
        Associative neural recall: runs query through fast-weight M_theta(q) to obtain
        the neurally recalled value prototype, and scores episodes by hybrid neural + key cosine!
        """
        q_s = (query or "").strip()
        if not q_s or not self.episodes:
            return {"found": False, "matches": [], "total_episodes": len(self.episodes)}

        q_vec = F.normalize(q_emb.detach().float().view(-1), dim=-1) if q_emb is not None else text_to_vector(q_s, self.dim)
        neural_v = F.normalize(self.net(q_vec.unsqueeze(0)).squeeze(0), dim=-1)

        scored = []
        q_low = q_s.lower()
        for ep in self.episodes:
            # 1) Neural fast-weight associative match: cos(M_theta(q), v_ep)
            neural_sim = float(torch.dot(neural_v, ep["v_vec"]).item())
            # 2) Direct semantic key/value similarity
            key_sim = float(torch.dot(q_vec, ep["k_vec"]).item())
            val_sim = float(torch.dot(q_vec, ep["v_vec"]).item())
            lex_bonus = 0.25 if (q_low in ep["key"].lower() or q_low in ep["value"].lower()) else 0.0
            score = 0.45 * neural_sim + 0.35 * key_sim + 0.20 * val_sim + lex_bonus
            scored.append((score, neural_sim, ep))

        scored.sort(key=lambda x: x[0], reverse=True)
        matches = []
        for score, n_sim, ep in scored[:top_k]:
            if score < 0.15:
                continue
            matches.append(
                {
                    "key": ep["key"],
                    "value": ep["value"],
                    "score": round(score, 4),
                    "neural_assoc_sim": round(n_sim, 4),
                    "tag": ep.get("tag", "general"),
                }
            )
        return {
            "found": bool(matches),
            "matches": matches,
            "total_episodes": len(self.episodes),
            "total_neural_updates": self.total_updates,
        }

    def stats(self) -> Dict[str, Any]:
        return {
            "algorithm": "Titans-Style Fast-Weight SwiGLU Neural Memory",
            "dim": self.dim,
            "hidden_dim": self.hidden_dim,
            "memory_params": sum(p.numel() for p in self.net.parameters()),
            "total_episodes": len(self.episodes),
            "total_neural_updates": self.total_updates,
            "save_path": str(self.save_path),
        }

    def save(self) -> None:
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "dim": self.dim,
                "hidden_dim": self.hidden_dim,
                "state_dict": self.net.state_dict(),
                "velocity": self.velocity,
                "episodes": self.episodes,
                "total_updates": self.total_updates,
            },
            str(self.save_path),
        )

    def load(self) -> None:
        ckpt = torch.load(str(self.save_path), map_location="cpu", weights_only=False)
        if ckpt.get("dim") == self.dim and ckpt.get("hidden_dim") == self.hidden_dim:
            self.net.load_state_dict(ckpt["state_dict"])
            self.velocity = ckpt.get("velocity", self.velocity)
            self.episodes = ckpt.get("episodes", [])
            self.total_updates = int(ckpt.get("total_updates", 0))
