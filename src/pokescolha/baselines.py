"""Baselines: referências simples que o MiniGPT precisa superar (ou explicar por que não).

1. Bigrama (modelo de linguagem n-gram, sugerido pelo tutorial para texto
   generativo): P(próximo token | token atual), contado no treino com
   suavização add-k. Mesma interface do MiniGPT → mesma geração e métricas.
2. Aleatório válido: sorteia 6 Pokémon reais (tipos corretos, linhas
   distintas) e um motivo citando uma característica pedida qualquer.
   Acerta o formato por construção; mede se a REDE escolhe melhor que o acaso.
3. Popularidade condicionada: para cada característica pedida, escolhe o
   Pokémon mais frequente associado a ela no treino. Baseline forte e
   determinístico (pouca diversidade).
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict

import torch
import torch.nn as nn

from .dataset import Lotes
from .dominio import CARACTERISTICAS, POKEDEX, POR_NOME
from .formato import interpretar_saida
from .gerador import MOTIVOS, pelo
from .metrics import caracteristica_do_motivo


class Bigrama(nn.Module):
    def __init__(self, vocab_size: int, T: int, k: float = 0.1):
        super().__init__()
        self.T, self.k = T, k
        self.register_buffer("log_probs", torch.full((vocab_size, vocab_size), -torch.log(torch.tensor(float(vocab_size)))))

    def ajustar(self, lotes: Lotes):
        V = self.log_probs.size(0)
        contagem = torch.zeros(V, V)
        for X, Y in lotes.sequencial(512):
            m = Y != -100
            contagem.index_put_((X[m], Y[m]), torch.ones(int(m.sum())), accumulate=True)
        contagem += self.k
        self.log_probs = torch.log(contagem / contagem.sum(1, keepdim=True))
        return self

    def forward(self, idx):
        return self.log_probs[idx]          # (B, T, V): "logits" = log P(próx | atual)


def _motivo(chave, nome, rng):
    an = CARACTERISTICAS[chave]["nome"]
    pn = pelo(an)
    return rng.choice(MOTIVOS).format(an=an, Pn=pn[0].upper() + pn[1:], nome=nome)


def _texto(nome, escolhas, rng):
    linhas = [f"{i}. {_motivo(ch, nome, rng)}: {p['nome']} ({'/'.join(p['tipos'])})"
              for i, (p, ch) in enumerate(escolhas, 1)]
    return "\n".join(linhas) + f"\nResumo: Time montado para {nome}."


def aleatorio_valido(nome: str, chaves: list[str], rng: random.Random) -> str:
    escolhas, linhas = [], set()
    for p in rng.sample(POKEDEX, len(POKEDEX)):
        if p["linha"] not in linhas:
            escolhas.append((p, rng.choice(chaves)))
            linhas.add(p["linha"])
        if len(escolhas) == 6:
            break
    return _texto(nome, escolhas, rng)


class Popularidade:
    def __init__(self, linhas_treino: list[dict]):
        self.por_chave = defaultdict(Counter)
        for r in linhas_treino:
            resp = r["texto"][len(r["prompt"]):]
            for m in interpretar_saida(resp)["equipe"]:
                ch = caracteristica_do_motivo(m["motivo"])
                if ch in r["chaves"] and m["pokemon"] in POR_NOME:
                    self.por_chave[ch][m["pokemon"]] += 1

    def gerar(self, nome: str, chaves: list[str], rng: random.Random) -> str:
        escolhas, linhas, rodada = [], set(), 0
        while len(escolhas) < 6 and rodada < 20:
            for ch in chaves:
                for nome_p, _ in self.por_chave[ch].most_common():
                    p = POR_NOME[nome_p]
                    if p["linha"] not in linhas:
                        escolhas.append((p, ch))
                        linhas.add(p["linha"])
                        break
                if len(escolhas) == 6:
                    break
            rodada += 1
        return _texto(nome, escolhas, rng)
