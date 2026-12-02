"""Etapa 2 — PREPARAÇÃO: data/raw → data/processed (camada PROCESSED/Silver).

Regras (todas registradas em reports/metrics/qualidade.json):
  1. Padroniza: remove espaços extras e normaliza a caixa das características.
  2. Valida o esquema: campos obrigatórios, nome não vazio, 2–6 características
     válidas e coerentes com as chaves, equipe com 6 Pokémon existentes,
     tipos iguais aos da Pokédex e sem repetir linha evolutiva.
  3. Registros inválidos vão para quarentena (não são apagados nem corrigidos
     por suposição).
  4. Remove duplicatas por conteúdo (ignorando id e data de exportação).

Uso: python -m pokescolha.data.prepare
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter

from ..dominio import POR_NOME, TEXTO_PARA_CHAVE
from ..utils import ROOT, read_jsonl, write_json, write_jsonl

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
CAMPOS = {"id", "exportado_em", "nome", "genero", "chaves", "caracteristicas", "equipe", "resumo"}


def padronizar(reg: dict) -> dict:
    reg = dict(reg)
    reg["nome"] = " ".join(str(reg.get("nome", "")).split())
    reg["caracteristicas"] = [" ".join(c.split()).lower() for c in reg.get("caracteristicas", [])]
    return reg


def validar(reg: dict) -> str | None:
    """Retorna o motivo da rejeição ou None se o registro é válido."""
    if set(reg) != CAMPOS:
        return "esquema_invalido"
    if not reg["nome"]:
        return "nome_vazio"
    if reg["genero"] not in ("m", "f"):
        return "genero_invalido"
    if not 2 <= len(reg["caracteristicas"]) <= 6 or len(reg["caracteristicas"]) != len(reg["chaves"]):
        return "quantidade_caracteristicas"
    for texto, chave in zip(reg["caracteristicas"], reg["chaves"]):
        if TEXTO_PARA_CHAVE.get(texto) != chave:
            return "caracteristica_desconhecida"
    if len(reg["equipe"]) != 6:
        return "equipe_incompleta"
    linhas = set()
    for m in reg["equipe"]:
        p = POR_NOME.get(m["pokemon"])
        if p is None:
            return "pokemon_inexistente"
        if list(m["tipos"]) != p["tipos"]:
            return "tipos_divergentes"
        linhas.add(p["linha"])
        if m["motivo_chave"] is not None and m["motivo_chave"] not in reg["chaves"]:
            return "motivo_fora_das_caracteristicas"
    if len(linhas) != 6:
        return "linha_evolutiva_repetida"
    if not reg["resumo"]:
        return "resumo_vazio"
    return None


def chave_conteudo(reg: dict) -> str:
    conteudo = {k: v for k, v in reg.items() if k not in ("id", "exportado_em")}
    return hashlib.sha256(json.dumps(conteudo, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def main():
    lotes = sorted(RAW.glob("lote_*.jsonl"))
    brutos = [r for lote in lotes for r in read_jsonl(lote)]
    validos, quarentena, vistos = [], [], set()
    motivos, duplicatas, padronizados = Counter(), 0, 0
    for reg in brutos:
        limpo = padronizar(reg)
        if limpo != reg:
            padronizados += 1
        motivo = validar(limpo)
        if motivo:
            motivos[motivo] += 1
            quarentena.append({"motivo": motivo, "registro": reg})
            continue
        h = chave_conteudo(limpo)
        if h in vistos:
            duplicatas += 1
            continue
        vistos.add(h)
        validos.append(limpo)

    write_jsonl(PROCESSED / "registros.jsonl", validos)
    write_jsonl(PROCESSED / "quarentena.jsonl", quarentena)
    relatorio = {
        "lotes_lidos": [l.name for l in lotes],
        "registros_raw": len(brutos),
        "padronizados": padronizados,
        "quarentena": len(quarentena),
        "motivos_quarentena": dict(motivos),
        "duplicatas_removidas": duplicatas,
        "registros_processed": len(validos),
        "perda_percentual": round(100 * (1 - len(validos) / len(brutos)), 3),
        "nulos_por_campo": {c: sum(1 for r in brutos if r.get(c) in (None, "", [])) for c in sorted(CAMPOS)},
    }
    write_json(ROOT / "reports" / "metrics" / "qualidade.json", relatorio)
    print(json.dumps(relatorio, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
