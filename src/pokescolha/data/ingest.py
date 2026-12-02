"""Etapa 1 — INGESTÃO (batch): sistema-fonte → data/raw/ (camada RAW/Bronze).

Cada lote simula uma exportação diária do sistema-fonte em JSON Lines.
Regras da camada RAW:
  * o conteúdo é gravado exatamente como chegou (com ruídos e duplicatas);
  * um lote já ingerido nunca é sobrescrito: se o arquivo existe com o mesmo
    SHA-256 registrado, a reexecução o ignora (idempotente); se o conteúdo
    divergir, a ingestão falha em vez de alterar a origem.

Uso: python -m pokescolha.data.ingest
"""
from __future__ import annotations

import datetime as dt
import json
import random
from pathlib import Path

from ..gerador import Especialista, injetar_ruido
from ..utils import ROOT, load_params, sha256_file

RAW = ROOT / "data" / "raw"


def gerar_lote(esp: Especialista, indice: int, cfg: dict) -> tuple[list[dict], dict]:
    rng = random.Random(cfg["seed"] * 1000 + indice)
    data_lote = dt.date(2026, 11, 1) + dt.timedelta(days=indice)
    linhas, stats = [], {"registros": 0, "ruidos": {}, "duplicatas": 0}
    for j in range(cfg["por_lote"]):
        reg = esp.gerar_registro(rng)
        if rng.random() < cfg["taxa_ruido"]:
            reg, tipo = injetar_ruido(reg, rng)
            stats["ruidos"][tipo] = stats["ruidos"].get(tipo, 0) + 1
        reg = {"id": f"L{indice:04d}-{j:05d}", "exportado_em": data_lote.isoformat(), **reg}
        linhas.append(reg)
        if rng.random() < cfg["taxa_duplicata"]:
            # reenvio do mesmo conteúdo com novo id (falha comum em integrações)
            linhas.append({**reg, "id": f"L{indice:04d}-{j:05d}-reenvio"})
            stats["duplicatas"] += 1
    stats["registros"] = len(linhas)
    return linhas, stats


def main():
    cfg = load_params()["ingest"]
    RAW.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW / "_ingestao.json"
    manifest = json.loads(manifest_path.read_text("utf8")) if manifest_path.exists() else {"lotes": {}}
    esp = Especialista()
    for i in range(1, cfg["n_lotes"] + 1):
        nome = f"lote_{i:04d}.jsonl"
        destino = RAW / nome
        if destino.exists() and nome in manifest["lotes"]:
            if sha256_file(destino) != manifest["lotes"][nome]["sha256"]:
                raise RuntimeError(f"{nome} foi alterado após a ingestão; RAW é imutável.")
            print(f"[ingest] {nome} já ingerido (hash confere) — ignorado")
            continue
        linhas, stats = gerar_lote(esp, i, cfg)
        tmp = destino.with_suffix(".tmp")
        with tmp.open("w", encoding="utf8") as f:
            for reg in linhas:
                f.write(json.dumps(reg, ensure_ascii=False) + "\n")
        tmp.replace(destino)
        manifest["lotes"][nome] = {"sha256": sha256_file(destino), **stats}
        print(f"[ingest] {nome}: {stats}")
    manifest["fonte"] = ("Simulador do sistema-fonte (pokescolha.gerador): regras autorais "
                         "de Afonso da Paz Brito Júnior sobre a Pokédex da 1ª geração. Dados sintéticos.")
    manifest["parametros"] = cfg
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), "utf8")


if __name__ == "__main__":
    main()
