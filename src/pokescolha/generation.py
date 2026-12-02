"""Inferência: checkpoint → função previsível que monta um time.

O que é REDE e o que é REGRA (o Prof. Gabriel Alencar pede essa separação):
  * Rede: escolhe cada token (Pokémon, tipos, motivo, resumo) a partir dos pesos.
  * Regras opcionais de decodificação, todas desligáveis e reportadas na resposta:
      - temperatura / top-k: controlam a amostragem das probabilidades da rede;
      - bloquear_repeticao: impede um Pokémon da mesma linha evolutiva de
        aparecer duas vezes (zera a probabilidade desses tokens).
  * Verificação pós-geração (metrics.avaliar_saida): confere o texto contra a
    Pokédex, mas NUNCA corrige a resposta.
"""
from __future__ import annotations

import time
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F

from .dominio import CARACTERISTICAS, POKEDEX, TEXTO_PARA_CHAVE
from .formato import FIM, interpretar_saida, prompt
from .model import Config, MiniGPT
from .tokenizer import Tokenizador
from .utils import ROOT

MINUSCULAS = {"da", "de", "do", "das", "dos", "e"}


def sem_acento(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


SEM_ACENTO_PARA_TEXTO = {sem_acento(t): t for t in TEXTO_PARA_CHAVE}


def normalizar_caracteristica(c: str) -> str | None:
    """'Corajosa ' → 'corajosa'; 'gosta de dragoes' → 'gosta de dragões'. None se desconhecida."""
    c = " ".join(c.strip().lower().split())
    return SEM_ACENTO_PARA_TEXTO.get(sem_acento(c))


def normalizar_nome(nome: str) -> str:
    return " ".join(p if p.lower() in MINUSCULAS else p[:1].upper() + p[1:].lower()
                    for p in nome.strip().split())


def carregar_modelo(path: Path, device="cpu") -> tuple[MiniGPT, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = MiniGPT(Config(**ckpt["config"]))
    model.load_state_dict(ckpt["modelo"])
    model.eval()
    return model, ckpt


def mapa_linhas(tok: Tokenizador) -> tuple[dict, dict]:
    """token-palavra do nome do Pokémon → linha evolutiva (para o bloqueio opcional)."""
    token_linha = {}
    for p in POKEDEX:
        ids = tok.encode(" " + p["nome"])
        if ids and ids[0] < len(tok.palavras):
            token_linha[ids[0]] = p["linha"]
    linha_tokens = {}
    for t, l in token_linha.items():
        linha_tokens.setdefault(l, []).append(t)
    return token_linha, linha_tokens


@torch.no_grad()
def gerar(model, tok: Tokenizador, idx: torch.Tensor, max_new_tokens: int, temperatura=0.7, top_k=10,
          bloquear_repeticao=False, gen: torch.Generator | None = None, mapas=None) -> tuple[torch.Tensor, int]:
    """Decodificação autorregressiva: prompt → logits → softmax → amostra → novo token → ..."""
    token_linha, linha_tokens = mapas or mapa_linhas(tok)
    usadas, bloqueios = set(), 0
    for _ in range(max_new_tokens):
        logits = model(idx[:, -model.T:])[:, -1, :] / max(temperatura, 1e-6)  # só a última posição
        if bloquear_repeticao and usadas:
            for linha in usadas:
                logits[:, linha_tokens[linha]] = float("-inf")
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")
        probs = F.softmax(logits, dim=-1)
        prox = torch.multinomial(probs, 1, generator=gen)
        t = prox.item()
        if bloquear_repeticao and t in token_linha:
            usadas.add(token_linha[t])
            bloqueios = len(usadas)
        idx = torch.cat([idx, prox], dim=1)
        if tok.decode(idx[0, -6:].tolist()).endswith(FIM):
            break
    return idx, bloqueios


class PokEscolha:
    """Fachada usada pela API, pela interface e pela avaliação."""

    def __init__(self, checkpoint: Path = ROOT / "models" / "best.pt",
                 tokenizer: Path = ROOT / "models" / "tokenizer.json", model=None):
        self.tok = Tokenizador.carregar(tokenizer)
        if model is None:
            self.model, self.ckpt = carregar_modelo(checkpoint)
        else:
            self.model, self.ckpt = model, {}
        self.mapas = mapa_linhas(self.tok)

    def montar_equipe(self, nome: str, caracteristicas: list[str], temperatura=0.7, top_k=10,
                      bloquear_repeticao=True, seed: int | None = None) -> dict:
        from .metrics import avaliar_saida
        nome_n = normalizar_nome(nome)
        caracts = [normalizar_caracteristica(c) for c in caracteristicas]
        if not nome_n or any(c is None for c in caracts) or not 2 <= len(caracts) <= 6:
            raise ValueError("Informe um nome e de 2 a 6 características da lista.")
        texto_prompt = self.tok.limpar(prompt(nome_n, caracts))
        idx = torch.tensor([self.tok.encode(texto_prompt)], dtype=torch.long)
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        inicio = time.perf_counter()
        saida, _ = gerar(self.model, self.tok, idx, self.model.T - idx.size(1), temperatura, top_k,
                         bloquear_repeticao, gen, self.mapas)
        ms = (time.perf_counter() - inicio) * 1000
        completo = self.tok.decode(saida[0].tolist())
        resposta = completo[len(texto_prompt):].replace(FIM, "").strip()
        chaves = [TEXTO_PARA_CHAVE[c] for c in caracts]
        return {
            "nome": nome_n,
            "caracteristicas": caracts,
            "texto": resposta,
            "estrutura": interpretar_saida(resposta),
            "verificacao": avaliar_saida(resposta, nome_n, chaves),
            "tokens_gerados": int(saida.size(1) - idx.size(1)),
            "tempo_ms": round(ms, 1),
            "decodificacao": {"temperatura": temperatura, "top_k": top_k,
                              "bloquear_repeticao": bloquear_repeticao, "seed": seed},
        }


def caracteristicas_disponiveis() -> dict:
    from .dominio import INTERESSES, PERSONALIDADE
    def item(ch):
        c = CARACTERISTICAS[ch]
        return {"chave": ch, "masculino": c["m"], "feminino": c["f"], "descricao": c["nome"]}
    return {"personalidade": [item(c) for c in PERSONALIDADE], "interesses": [item(c) for c in INTERESSES]}
