"""MiniGPT do PokEscolha — Transformer causal com atenção implementada à mão.

Mesma estrutura da aula "Construindo um MiniGPT do zero" (Prof. Hendrick Maia):
Head → MultiHeadAttention → FeedForward → TransformerBlock → MiniGPT.
Pesos iniciam ALEATÓRIOS; nenhum checkpoint pré-treinado é usado.

Shapes (B = batch, T = posições, d = dimensão, |V| = vocabulário):
    idx (B, T) → embeddings (B, T, d) → L blocos (B, T, d) → logits (B, T, |V|)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int
    d: int = 128        # dimensão dos embeddings
    T: int = 256        # janela de contexto (máximo de tokens vistos)
    L: int = 4          # número de blocos Transformer
    h: int = 4          # cabeças de atenção por bloco
    dropout: float = 0.1

    def to_dict(self):
        return asdict(self)


class Head(nn.Module):
    """Uma cabeça de atenção causal: softmax(QKᵀ/√d_head + máscara) V."""

    def __init__(self, d, head_dim, T, dropout):
        super().__init__()
        self.query = nn.Linear(d, head_dim, bias=False)   # W_Q
        self.key = nn.Linear(d, head_dim, bias=False)     # W_K
        self.value = nn.Linear(d, head_dim, bias=False)   # W_V
        self.register_buffer("mask", torch.tril(torch.ones(T, T)), persistent=False)  # triangular inferior (recriada, não salva)
        self.dropout = nn.Dropout(dropout)
        self.head_dim = head_dim

    def forward(self, x):                       # x: (B, T, d)
        Q, K, V = self.query(x), self.key(x), self.value(x)      # (B, T, head_dim)
        scores = Q @ K.transpose(-2, -1) / (self.head_dim ** 0.5)  # (B, T, T)
        t = x.size(1)
        # posição i só pode olhar para posições j <= i (não vê o futuro)
        scores = scores.masked_fill(self.mask[:t, :t] == 0, float("-inf"))
        A = self.dropout(F.softmax(scores, dim=-1))  # pesos de atenção; cada linha soma 1
        return A @ V                                  # (B, T, head_dim)


class MultiHeadAttention(nn.Module):
    def __init__(self, d, h, T, dropout):
        super().__init__()
        assert d % h == 0, "d precisa ser divisível por h"
        self.heads = nn.ModuleList([Head(d, d // h, T, dropout) for _ in range(h)])
        self.projection = nn.Linear(d, d)   # combina as h cabeças
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([head(x) for head in self.heads], dim=-1)  # h × (d/h) = d
        return self.dropout(self.projection(out))


class FeedForward(nn.Module):
    """Rede aplicada a cada posição: d → 4d → GELU → d."""

    def __init__(self, d, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pré-normalização + conexões residuais: x + Atenção(LN(x)); x + FFN(LN(x))."""

    def __init__(self, d, h, T, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attention = MultiHeadAttention(d, h, T, dropout)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = FeedForward(d, dropout)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class MiniGPT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.T = cfg.T
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d)
        self.position_embedding = nn.Embedding(cfg.T, cfg.d)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg.d, cfg.h, cfg.T, cfg.dropout) for _ in range(cfg.L)])
        self.ln_final = nn.LayerNorm(cfg.d)
        self.lm_head = nn.Linear(cfg.d, cfg.vocab_size)   # d → |V| (logits)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        # inicialização aleatória pequena (pesos começam do zero conhecimento)
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx):                       # idx: (B, T) inteiros
        B, t = idx.shape
        if t > self.T:
            raise ValueError(f"Sequência com {t} tokens excede a janela T={self.T}")
        pos = torch.arange(t, device=idx.device)
        x = self.dropout(self.token_embedding(idx) + self.position_embedding(pos))
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_final(x))     # (B, T, |V|)

    def n_parametros(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
