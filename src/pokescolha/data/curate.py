"""Etapa 3 — CURADORIA: data/processed → data/curated (camada CURATED/Gold).

Divisão sem vazamento:
  * GRUPO = conjunto de características (sem ordem). Todos os registros com o
    mesmo conjunto vão para o MESMO split (hash determinístico do grupo), então
    validação e teste só têm combinações de características nunca vistas no treino.
  * NOMES RESERVADOS: alguns nomes de pessoas só podem aparecer no teste.
    Registros de treino/validação com esses nomes são descartados (e contados).
  * O tokenizador é ajustado SOMENTE com textos de treino.

Saídas: train/validation/test.jsonl, tokenizer.json (cópia em models/) e manifest.json.
Uso: python -m pokescolha.data.curate
"""
from __future__ import annotations

import hashlib
import random
from collections import Counter

from ..dominio import NOMES_F, NOMES_M
from ..formato import prompt, texto_de_registro
from ..tokenizer import Tokenizador
from ..utils import ROOT, load_params, read_jsonl, sha256_file, write_json, write_jsonl

PROCESSED = ROOT / "data" / "processed"
CURATED = ROOT / "data" / "curated"


def grupo(reg: dict) -> str:
    return "|".join(sorted(reg["chaves"]))


def split_do_grupo(g: str, seed: int, frac_val: float, frac_test: float) -> str:
    u = int(hashlib.sha256(f"{seed}:{g}".encode()).hexdigest()[:12], 16) / 16 ** 12
    if u < frac_test:
        return "test"
    if u < frac_test + frac_val:
        return "validation"
    return "train"


def nomes_reservados(seed: int, n: int) -> list[str]:
    rng = random.Random(seed)
    return sorted(rng.sample(NOMES_F, n // 2) + rng.sample(NOMES_M, n - n // 2))


def main():
    params = load_params()
    cfg = params["split"]
    registros = read_jsonl(PROCESSED / "registros.jsonl")
    reservados = set(nomes_reservados(cfg["seed"], cfg["n_nomes_reservados"]))

    splits = {"train": [], "validation": [], "test": []}
    descartados_nome_reservado = 0
    for reg in registros:
        s = split_do_grupo(grupo(reg), cfg["seed"], cfg["frac_val"], cfg["frac_test"])
        if s != "test" and reg["nome"] in reservados:
            descartados_nome_reservado += 1
            continue
        splits[s].append({
            "id": reg["id"],
            "nome": reg["nome"],
            "genero": reg["genero"],
            "chaves": reg["chaves"],
            "caracteristicas": reg["caracteristicas"],
            "grupo": grupo(reg),
            "prompt": prompt(reg["nome"], reg["caracteristicas"]),
            "texto": texto_de_registro(reg),
        })

    # --- checagens de vazamento (falham alto se algo estiver errado) ---
    grupos = {s: {r["grupo"] for r in rs} for s, rs in splits.items()}
    assert not grupos["train"] & grupos["validation"], "grupo compartilhado treino/validação"
    assert not grupos["train"] & grupos["test"], "grupo compartilhado treino/teste"
    assert not grupos["validation"] & grupos["test"], "grupo compartilhado validação/teste"
    assert not any(r["nome"] in reservados for s in ("train", "validation") for r in splits[s])
    textos_treino = {r["texto"] for r in splits["train"]}
    assert not any(r["texto"] in textos_treino for s in ("validation", "test") for r in splits[s])

    # --- tokenizador ajustado só com o treino ---
    tok = Tokenizador.treinar([r["texto"] for r in splits["train"]],
                              params["tokenizer"]["min_freq"], set(NOMES_F) | set(NOMES_M))
    CURATED.mkdir(parents=True, exist_ok=True)
    tok.salvar(CURATED / "tokenizer.json")
    comprimentos = {s: [len(tok.encode(r["texto"])) for r in rs] for s, rs in splits.items()}

    for s, rs in splits.items():
        write_jsonl(CURATED / f"{s}.jsonl", rs)

    teste_com_nome_reservado = sum(r["nome"] in reservados for r in splits["test"])
    manifest = {
        "dataset": "pokescolha-curated",
        "versao": "1.0",
        "fonte": "Sintético — simulador do sistema-fonte (regras autorais) sobre a Pokédex da 1ª geração",
        "licenca": "Código e dados sintéticos: MIT. Nomes de Pokémon são marcas de Nintendo/Game Freak/"
                   "The Pokémon Company, usados apenas para fins acadêmicos, sem imagens.",
        "dados_pessoais": "Não há: nomes de pessoas são sorteados de listas genéricas ou sílabas aleatórias.",
        "unidade_de_observacao": "Um pedido (nome + 2 a 6 características) e o time de 6 Pokémon com motivos",
        "alvo": "Texto do time (6 linhas + resumo) após 'Equipe:'",
        "registros_processed": len(registros),
        "contagens": {s: len(rs) for s, rs in splits.items()},
        "grupos_unicos": {s: len(g) for s, g in grupos.items()},
        "descartados_nome_reservado": descartados_nome_reservado,
        "nomes_reservados_ao_teste": sorted(reservados),
        "teste_com_nome_reservado": teste_com_nome_reservado,
        "estrategia_split": "Por grupo de características (hash SHA-256 com seed), 80/10/10 aproximado; "
                            "nomes reservados só no teste",
        "seed": cfg["seed"],
        "tokenizador": {"tipo": "híbrido palavra+caractere", "ajustado_em": "train",
                        "vocab_size": tok.vocab_size, "palavras": len(tok.palavras),
                        "caracteres": len(tok.chars), "min_freq": params["tokenizer"]["min_freq"]},
        "tokens_por_exemplo": {s: {"min": min(c), "media": round(sum(c) / len(c), 1), "max": max(c)}
                               for s, c in comprimentos.items()},
        "tokens_total_treino": sum(comprimentos["train"]),
        "n_caracteristicas_distribuicao": {s: dict(sorted(Counter(len(r["chaves"]) for r in rs).items()))
                                           for s, rs in splits.items()},
        "sha256": {s: sha256_file(CURATED / f"{s}.jsonl") for s in splits} |
                  {"tokenizer": sha256_file(CURATED / "tokenizer.json")},
        "checagens_de_vazamento": ["grupos disjuntos entre splits", "nomes reservados ausentes de treino/validação",
                                   "nenhum texto de validação/teste idêntico a um de treino",
                                   "tokenizador ajustado apenas no treino"],
        "pesos_pre_treinados": False,
    }
    write_json(CURATED / "manifest.json", manifest)
    print({k: manifest[k] for k in ("contagens", "grupos_unicos", "descartados_nome_reservado",
                                     "teste_com_nome_reservado", "tokenizador", "tokens_por_exemplo")})


if __name__ == "__main__":
    main()
