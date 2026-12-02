"""Formato textual único usado no treino, na inferência e na avaliação.

    Nome: Ana
    Características: corajosa, ama o mar
    Equipe:
    1. <motivo>: <Pokémon> (<Tipo>/<Tipo>)
    ... (6 linhas)
    Resumo: <frase>
    ###
"""
from __future__ import annotations

import re

MARCA = "Equipe:\n"
FIM = "###"
PADRAO_LINHA = re.compile(r"^(\d)\. (.+): (.+?) \((.+?)\)$")


def prompt(nome: str, caracteristicas: list[str]) -> str:
    return f"Nome: {nome}\nCaracterísticas: {', '.join(caracteristicas)}\n{MARCA}"


def texto_de_registro(reg: dict) -> str:
    linhas = [prompt(reg["nome"], reg["caracteristicas"]).rstrip("\n")]
    for i, m in enumerate(reg["equipe"], start=1):
        linhas.append(f"{i}. {m['motivo']}: {m['pokemon']} ({'/'.join(m['tipos'])})")
    linhas.append(f"Resumo: {reg['resumo']}")
    return "\n".join(linhas) + f"\n{FIM}\n"


def interpretar_saida(texto: str) -> dict:
    """Extrai a estrutura de um texto gerado (sem corrigir nada)."""
    membros, resumo = [], None
    for linha in texto.splitlines():
        m = PADRAO_LINHA.match(linha.strip())
        if m:
            membros.append({"posicao": int(m.group(1)), "motivo": m.group(2),
                            "pokemon": m.group(3), "tipos": m.group(4).split("/")})
        elif linha.startswith("Resumo:"):
            resumo = linha[len("Resumo:"):].strip()
    return {"equipe": membros, "resumo": resumo}
