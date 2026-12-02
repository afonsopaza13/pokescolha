"""Etapa 5 — AVALIAÇÃO FINAL do checkpoint selecionado (e dos baselines).

Protocolo:
  1. O checkpoint models/best.pt já foi escolhido pela VALIDAÇÃO (experiments.py).
  2. Antes de abrir o teste, grava reports/metrics/protocolo.json com o SHA-256
     do checkpoint congelado e dos dados de teste.
  3. Avalia validação e teste UMA vez, com as mesmas sementes para todos.
  4. Métricas de linguagem (NLL/perplexidade dos tokens de resposta) e
     métricas da tarefa (metrics.py) — com e sem a regra de bloqueio.

Uso: python -m pokescolha.evaluate
"""
from __future__ import annotations

import datetime as dt
import json
import math
import random
from collections import defaultdict

import torch
import torch.nn as nn

from .baselines import Bigrama, Popularidade, aleatorio_valido
from .dataset import Lotes
from .generation import PokEscolha, carregar_modelo, gerar, mapa_linhas
from .metrics import METRICAS, agregar, avaliar_saida
from .tokenizer import Tokenizador
from .train import loss_media
from .utils import ROOT, load_params, read_jsonl, sha256_file, write_json, write_jsonl

CURATED = ROOT / "data" / "curated"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"


def amostrar(linhas, n, seed):
    rng = random.Random(seed)
    return rng.sample(linhas, min(n, len(linhas)))


def gerar_com_modelo(model, tok, mapas, perfis, cfg, bloquear, seed):
    saidas = []
    gen = torch.Generator().manual_seed(seed)
    for r in perfis:
        idx = torch.tensor([tok.encode(r["prompt"])], dtype=torch.long)
        out, _ = gerar(model, tok, idx, model.T - idx.size(1), cfg["temperatura"], cfg["top_k"],
                       bloquear, gen, mapas)
        saidas.append(tok.decode(out[0].tolist())[len(r["prompt"]):].replace("###", "").strip())
    return saidas


def main():
    params = load_params()
    ev = params["evaluate"]
    torch.set_num_threads(params["train"]["threads"])
    tok = Tokenizador.carregar(MODELS / "tokenizer.json")
    model, ckpt = carregar_modelo(MODELS / "best.pt")
    inicial, _ = carregar_modelo(MODELS / "initial.pt")
    mapas = mapa_linhas(tok)

    linhas = {s: read_jsonl(CURATED / f"{s}.jsonl") for s in ("train", "validation", "test")}
    write_json(REPORTS / "metrics" / "protocolo.json", {
        "congelado_em": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "checkpoint": "models/best.pt", "checkpoint_sha256": sha256_file(MODELS / "best.pt"),
        "run_de_origem": ckpt.get("run_name"), "passo": ckpt.get("passo"),
        "selecao": "menor loss de validação completa entre 3 runs (experiments.py)",
        "teste_sha256": sha256_file(CURATED / "test.jsonl"),
        "regra": "nenhum ajuste de dados, arquitetura ou pesos após abrir o teste",
    })

    # ---- 1. Métricas de linguagem (teacher forcing) ----
    lotes = {s: Lotes(linhas[s], tok, model.T) for s in ("train", "validation", "test")}
    bigrama = Bigrama(tok.vocab_size, model.T).ajustar(lotes["train"])
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    linguagem = {}
    for nome, m in {"minigpt": model, "minigpt_sem_treino": inicial, "bigrama": bigrama}.items():
        linguagem[nome] = {}
        for s in ("validation", "test"):
            nll = loss_media(m, lotes[s], loss_fn)
            linguagem[nome][s] = {"nll": round(nll, 4), "perplexidade": round(math.exp(nll), 3)}
        print(nome, linguagem[nome], flush=True)

    # ---- 2. Métricas da tarefa (geração livre) ----
    pop = Popularidade(linhas["train"])
    tarefa, amostras = {}, {}
    for s, n in (("validation", ev["n_val"]), ("test", ev["n_test"])):
        perfis = amostrar(linhas[s], n, ev["seed"])
        sistemas = {
            "minigpt_sem_bloqueio": gerar_com_modelo(model, tok, mapas, perfis, ev, False, ev["seed"]),
            "minigpt_com_bloqueio": gerar_com_modelo(model, tok, mapas, perfis, ev, True, ev["seed"]),
            "bigrama": gerar_com_modelo(bigrama, tok, mapas, perfis, ev, False, ev["seed"]),
            "aleatorio_valido": [aleatorio_valido(r["nome"], r["chaves"], random.Random(ev["seed"] + i))
                                 for i, r in enumerate(perfis)],
            "popularidade": [pop.gerar(r["nome"], r["chaves"], random.Random(ev["seed"] + i))
                             for i, r in enumerate(perfis)],
        }
        if s == "test":  # pesos aleatórios: referência "antes do treino" (amostra pequena)
            sistemas["minigpt_sem_treino"] = gerar_com_modelo(inicial, tok, mapas, perfis[:20], ev, False, ev["seed"])
        tarefa[s] = {}
        for nome, saidas in sistemas.items():
            res = [avaliar_saida(t, r["nome"], r["chaves"]) for t, r in zip(saidas, perfis)]
            tarefa[s][nome] = agregar(res)
            print(s, nome, tarefa[s][nome], flush=True)
            if nome.startswith("minigpt_com") or nome.startswith("minigpt_sem_b"):
                amostras[(s, nome)] = [{"id": r["id"], "nome": r["nome"], "caracteristicas": r["caracteristicas"],
                                        "chaves": r["chaves"], "saida": t, "referencia": r["texto"][len(r["prompt"]):],
                                        "metricas": {k: v for k, v in m.items() if k != "pokemons"}}
                                       for r, t, m in zip(perfis, saidas, res)]

    # ---- 3. Recortes do teste (por nº de características / nome reservado) ----
    manifest = json.loads((CURATED / "manifest.json").read_text("utf8"))
    reservados = set(manifest["nomes_reservados_ao_teste"])
    recortes = defaultdict(list)
    for a in amostras[("test", "minigpt_com_bloqueio")]:
        recortes[f"{len(a['chaves'])}_caracteristicas"].append(a["metricas"] | {"pokemons": []})
        recortes["nome_reservado" if a["nome"] in reservados else "nome_comum"].append(a["metricas"] | {"pokemons": []})
    recortes_agg = {k: {m: round(100 * sum(r[m] for r in v) / len(v), 2) for m in METRICAS} | {"n": len(v)}
                    for k, v in sorted(recortes.items())}

    write_json(REPORTS / "metrics" / "avaliacao.json", {
        "checkpoint_sha256": sha256_file(MODELS / "best.pt"),
        "decodificacao": {"temperatura": ev["temperatura"], "top_k": ev["top_k"], "seed": ev["seed"]},
        "linguagem": linguagem, "tarefa": tarefa, "recortes_teste_com_bloqueio": recortes_agg,
        "nota": "Validação e teste usam combinações de características nunca vistas no treino; "
                "parte do teste usa nomes de pessoas reservados. As métricas da tarefa são checagens "
                "automáticas contra a Pokédex e as regras do especialista.",
    })
    for (s, nome), a in amostras.items():
        write_jsonl(REPORTS / f"amostras_{s}_{nome}.jsonl", a)
    print("Avaliação salva em reports/metrics/avaliacao.json")


if __name__ == "__main__":
    main()
