"""Transforma textos curados em tensores (X, Y) para previsão do próximo token.

Para cada exemplo com tokens s = [s0, s1, ..., sn]:
    X = s[:-1]   e   Y = s[1:]   (Y_t = X_{t+1})
A perda só é calculada na RESPOSTA (depois de "Equipe:\\n"): posições do
prompt recebem alvo -100, ignorado pela CrossEntropyLoss. O modelo aprende a
montar o time, não a inventar o pedido do usuário.
"""
from __future__ import annotations

import torch

from .formato import MARCA
from .tokenizer import Tokenizador

IGNORAR = -100


class Lotes:
    def __init__(self, linhas: list[dict], tok: Tokenizador, T: int, pad_id: int = 0):
        seqs, n_prompts = [], []
        for r in linhas:
            s = tok.encode(r["texto"])
            if len(s) > T + 1:
                raise ValueError(f"Exemplo {r['id']} com {len(s)} tokens excede T+1={T + 1}")
            seqs.append(s)
            n_prompts.append(len(tok.encode(r["texto"][: r["texto"].index(MARCA) + len(MARCA)])))
        n_max = max(len(s) for s in seqs)
        self.dados = torch.full((len(seqs), n_max), pad_id, dtype=torch.long)
        self.alvos = torch.full((len(seqs), n_max), IGNORAR, dtype=torch.long)
        self.comp = torch.tensor([len(s) for s in seqs])
        for i, (s, n_p) in enumerate(zip(seqs, n_prompts)):
            self.dados[i, : len(s)] = torch.tensor(s)
            self.alvos[i, n_p: len(s)] = torch.tensor(s[n_p:])

    def __len__(self):
        return len(self.dados)

    def lote(self, ids: torch.Tensor):
        n = int(self.comp[ids].max())
        return self.dados[ids, : n - 1], self.alvos[ids, 1:n]

    def aleatorio(self, batch_size: int, gen: torch.Generator):
        return self.lote(torch.randint(0, len(self), (batch_size,), generator=gen))

    def sequencial(self, batch_size: int, limite: int | None = None):
        n = len(self) if limite is None else min(limite, len(self))
        for i in range(0, n, batch_size):
            yield self.lote(torch.arange(i, min(i + batch_size, n)))
