"""Simulador do sistema-fonte do PokEscolha.

Representa o "especialista" que monta times de 6 Pokémon por regras explícitas
(lógica original de MiniGPT_Pokemon_10.py, de Afonso da Paz Brito Júnior).
Cada chamada produz um REGISTRO ESTRUTURADO, como um sistema exportaria.
A rede neural não vê estas regras: aprende somente com os textos exportados.

O simulador também injeta, de forma controlada e documentada, ruídos típicos
de exportação (duplicatas, espaços, caixa inconsistente, nome vazio e Pokémon
inexistente) para que a camada PROCESSED tenha problemas reais a tratar.
"""
from __future__ import annotations

import math
import random
from collections import Counter

from .dominio import (CARACTERISTICAS, INTERESSES, NOMES_F, NOMES_M, PERSONALIDADE,
                      POKEDEX, SILABAS)

BETA = 1.2

MOTIVOS = [
    "{Pn} de {nome}",
    "{Pn}",
    "Combinando com {an} de {nome}",
    "Refletindo {an}",
    "Para representar {an} de {nome}",
]
MOTIVOS_EQUILIBRIO = [
    "Para equilibrar os tipos",
    "Para cobrir fraquezas do time",
    "Para trazer um tipo que faltava",
]
RESUMOS_2 = [
    "a equipe de {nome} tem base {t1} e {t2}, unindo {a1} e {a2}.",
    "um time com foco em {t1} e {t2} para traduzir {a1} e {a2} de {nome}.",
    "{nome} ganha uma equipe centrada em {t1} e {t2}, pensada para {a1} e {a2}.",
]
RESUMOS_1 = [
    "a equipe de {nome} tem base {t1} e {t2}, toda pensada para {a1}.",
    "{nome} ganha um time centrado em {t1} e {t2}, que traduz {a1}.",
]


def pontuar_sem_cache(p, chave):
    c = CARACTERISTICAS[chave]
    s = 0.0
    if any(t in c["tipos"] for t in p["tipos"]):
        s += 2.0
    s += 1.5 * len(p["tags"] & set(c["tags"]))
    if p["nome"] in c.get("extras", []):
        s += 3.0
    return s


TABELA = {(p["nome"], ch): pontuar_sem_cache(p, ch) for p in POKEDEX for ch in CARACTERISTICAS}


def pontuar(p, chave):
    """Afinidade (regra) entre um Pokémon e uma característica. >0 = coerente."""
    return TABELA[(p["nome"], chave)]


def pelo(nome_com_artigo):
    artigo, resto = nome_com_artigo.split(" ", 1)
    return {"a": "pela", "o": "pelo"}[artigo] + " " + resto


def sortear_pessoa(rng, nomes_f=NOMES_F, nomes_m=NOMES_M):
    if rng.random() < 0.5:
        if rng.random() < 0.5:
            return rng.choice(nomes_f), "f"
        return rng.choice(nomes_m), "m"
    nome = "".join(rng.choice(SILABAS) for _ in range(rng.randint(2, 3))).capitalize()
    genero = "f" if nome.endswith("a") else rng.choice("mf")
    return nome, genero


class Especialista:
    """Monta times por regras ponderadas (com correção de popularidade)."""

    def __init__(self, calibrar: bool = True):
        self.correcao = {p["nome"]: 1.0 for p in POKEDEX}
        if calibrar:
            self._calibrar()

    def peso_base(self, p):
        w = 1.0 if p["final"] else 0.45
        if p["lendario"]:
            w *= 0.35
        return w * self.correcao[p["nome"]]

    def sortear(self, candidatos, pontuacoes, rng):
        pesos = [self.peso_base(p) * math.exp(BETA * s) for p, s in zip(candidatos, pontuacoes)]
        return rng.choices(candidatos, weights=pesos, k=1)[0]

    def montar_equipe(self, chaves, rng):
        equipe, linhas_usadas = [], set()

        def adicionar(p, motivo):
            equipe.append((p, motivo))
            linhas_usadas.add(p["linha"])

        def livres():
            principais = Counter(p["tipos"][0] for p, _ in equipe)
            return [p for p in POKEDEX
                    if p["linha"] not in linhas_usadas and principais[p["tipos"][0]] < 2]

        for ch in chaves:
            cands = [p for p in livres() if pontuar(p, ch) > 0]
            if cands:
                adicionar(self.sortear(cands, [pontuar(p, ch) for p in cands], rng), ch)

        n_equilibrio = 1 if rng.random() < 0.3 else 0
        while len(equipe) < 6 - n_equilibrio:
            cands = [p for p in livres() if sum(pontuar(p, ch) for ch in chaves) > 0]
            if not cands:
                break
            p = self.sortear(cands, [sum(pontuar(q, ch) for ch in chaves) for q in cands], rng)
            notas = {ch: pontuar(p, ch) for ch in chaves}
            melhor = max(notas.values())
            adicionar(p, rng.choice([ch for ch, v in notas.items() if v == melhor]))

        while len(equipe) < 6:
            presentes = {t for p, _ in equipe for t in p["tipos"]}
            cands = [p for p in livres() if not set(p["tipos"]) & presentes] or livres()
            adicionar(self.sortear(cands, [0.0] * len(cands), rng), None)
        return equipe

    def _calibrar(self):
        """Reduz a super-representação de alguns Pokémon (3 rodadas determinísticas)."""
        for rodada in range(3):
            rng = random.Random(100 + rodada)
            cont = Counter()
            for _ in range(4000):
                reg = self.gerar_registro(rng)
                cont.update(m["pokemon"] for m in reg["equipe"])
            media = sum(cont.values()) / len(POKEDEX)
            for p in POKEDEX:
                fator = (media / max(cont[p["nome"]], 1)) ** 0.5
                self.correcao[p["nome"]] = min(max(self.correcao[p["nome"]] * fator, 0.05), 20.0)

    def gerar_registro(self, rng, nomes_f=NOMES_F, nomes_m=NOMES_M):
        nome, genero = sortear_pessoa(rng, nomes_f, nomes_m)
        n_total = rng.choices([2, 3, 4, 5, 6], weights=[20, 30, 25, 15, 10])[0]
        n_pers = rng.randint(max(1, n_total - 3), min(n_total, 4))
        chaves = rng.sample(PERSONALIDADE, n_pers) + rng.sample(INTERESSES, n_total - n_pers)
        rng.shuffle(chaves)
        equipe = self.montar_equipe(chaves, rng)

        membros = []
        for p, ch in equipe:
            if ch is None:
                motivo = rng.choice(MOTIVOS_EQUILIBRIO)
            else:
                an = CARACTERISTICAS[ch]["nome"]
                pn = pelo(an)
                motivo = rng.choice(MOTIVOS).format(an=an, Pn=pn[0].upper() + pn[1:], nome=nome)
            membros.append({"pokemon": p["nome"], "tipos": list(p["tipos"]),
                            "motivo_chave": ch, "motivo": motivo})

        cont_tipos = Counter(t for p, _ in equipe for t in p["tipos"])
        top = [t for t, _ in cont_tipos.most_common(2)]
        t1, t2 = (top + top)[:2]
        cont_ch = Counter(ch for _, ch in equipe if ch is not None)
        principais = [ch for ch, _ in cont_ch.most_common(2)]
        if len(principais) >= 2:
            a1, a2 = (CARACTERISTICAS[ch]["nome"] for ch in principais)
            resumo = rng.choice(RESUMOS_2).format(nome=nome, t1=t1, t2=t2, a1=a1, a2=a2)
        else:
            a1 = CARACTERISTICAS[principais[0]]["nome"]
            resumo = rng.choice(RESUMOS_1).format(nome=nome, t1=t1, t2=t2, a1=a1)
        return {
            "nome": nome,
            "genero": genero,
            "chaves": chaves,
            "caracteristicas": [CARACTERISTICAS[ch][genero] for ch in chaves],
            "equipe": membros,
            "resumo": resumo[0].upper() + resumo[1:],
        }


def injetar_ruido(reg: dict, rng: random.Random) -> tuple[dict, str]:
    """Aplica UM defeito de exportação simulado. Retorna (registro, tipo_do_defeito)."""
    import copy
    reg = copy.deepcopy(reg)
    tipo = rng.choice(["espacos", "caixa", "nome_vazio", "pokemon_invalido"])
    if tipo == "espacos":
        reg["nome"] = "  " + reg["nome"] + " "
        reg["caracteristicas"] = [" " + c + "  " for c in reg["caracteristicas"]]
    elif tipo == "caixa":
        reg["caracteristicas"] = [c.upper() for c in reg["caracteristicas"]]
    elif tipo == "nome_vazio":
        reg["nome"] = ""
    elif tipo == "pokemon_invalido":
        reg["equipe"][rng.randrange(6)]["pokemon"] = "Missingno"
    return reg, tipo
