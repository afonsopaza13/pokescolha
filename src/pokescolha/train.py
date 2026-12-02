"""Treino do MiniGPT a partir de pesos aleatórios, com rastreio no MLflow.

Ciclo de cada passo (o que a banca pede para apontar no código):
    1. optimizer.zero_grad()   → limpa gradientes anteriores
    2. logits = model(X)       → forward
    3. loss = loss_fn(...)     → cross-entropy do próximo token (só na resposta)
    4. loss.backward()         → backpropagation (regra da cadeia)
    5. optimizer.step()        → AdamW atualiza os pesos
A cada `eval_interval` passos mede a loss de validação SEM atualizar pesos e
salva o melhor checkpoint pela validação (o teste nunca é usado aqui).

Uso: python -m pokescolha.train --run-name lr_1e-3 --lr 1e-3
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path

import torch
import torch.nn as nn

from .dataset import Lotes
from .model import Config, MiniGPT
from .tokenizer import Tokenizador
from .utils import ROOT, load_params, read_jsonl, set_seed, sha256_file, write_json

CURATED = ROOT / "data" / "curated"
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def configurar_mlflow(mlflow):
    """Backend SQLite (mlflow.db) + artefatos em ./mlartifacts, ambos relativos à raiz do projeto."""
    os.chdir(ROOT)  # caminhos relativos → o projeto funciona em qualquer máquina
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    if mlflow.get_experiment_by_name("pokescolha") is None:
        mlflow.create_experiment("pokescolha", artifact_location="mlartifacts")
    mlflow.set_experiment("pokescolha")


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "desconhecido"


@torch.no_grad()
def loss_media(model, lotes: Lotes, loss_fn, limite=None, batch_size=64) -> float:
    """NLL média por token de RESPOSTA (sem atualizar pesos)."""
    estava_treinando = model.training
    model.eval()
    dev = next(model.parameters(), torch.empty(0)).device
    soma, n = 0.0, 0
    for X, Y in lotes.sequencial(batch_size, limite):
        X, Y = X.to(dev), Y.to(dev)
        logits = model(X)
        validos = int((Y != -100).sum())
        soma += loss_fn(logits.reshape(-1, logits.size(-1)), Y.reshape(-1)).item() * validos
        n += validos
    model.train(estava_treinando)
    return soma / n


def lr_no_passo(passo, max_steps, lr, min_ratio, warmup=100):
    """Aquecimento linear + decaimento cosseno até lr*min_ratio."""
    if passo < warmup:
        return lr * (passo + 1) / warmup
    prog = (passo - warmup) / max(1, max_steps - warmup)
    return lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))


def salvar(path: Path, model, cfg: Config, extra: dict):
    tmp = Path(str(path) + ".tmp")
    torch.save({"modelo": model.state_dict(), "config": cfg.to_dict(), **extra}, tmp)
    tmp.replace(path)


def plotar(hist: list[dict], destino: Path, titulo: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    passos = [h["passo"] for h in hist]
    plt.figure(figsize=(7, 4))
    plt.plot(passos, [h["loss_treino"] for h in hist], label="treino")
    plt.plot(passos, [h["loss_val"] for h in hist], label="validação")
    plt.xlabel("passo")
    plt.ylabel("loss (cross-entropy por token)")
    plt.title(titulo)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(destino, dpi=120)
    plt.close()


def treinar(run_name: str, overrides: dict | None = None, saida: Path | None = None) -> dict:
    import mlflow

    params = load_params()
    mp, tp = dict(params["model"]), dict(params["train"])
    tp.update(overrides or {})
    saida = saida or ROOT / "runs" / run_name
    saida.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(tp["threads"])
    set_seed(tp["seed"])

    tok = Tokenizador.carregar(CURATED / "tokenizer.json")
    treino = Lotes(read_jsonl(CURATED / "train.jsonl"), tok, mp["T"])
    val = Lotes(read_jsonl(CURATED / "validation.jsonl"), tok, mp["T"])
    cfg = Config(vocab_size=tok.vocab_size, **mp)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # CPU na entrega; GPU no Colab
    model = MiniGPT(cfg).to(device)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tp["lr"], weight_decay=tp["weight_decay"])
    gen = torch.Generator().manual_seed(tp["seed"])

    manifest = json.loads((CURATED / "manifest.json").read_text("utf8"))
    meta = {"run_name": run_name, "train_params": tp, "n_parametros": model.n_parametros(),
            "dataset_sha256": manifest["sha256"], "git_commit": git_commit(),
            "torch_version": str(torch.__version__), "dispositivo": str(device),
            "pesos_pre_treinados": False}

    configurar_mlflow(mlflow)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({**{f"model.{k}": v for k, v in mp.items()},
                           **{f"train.{k}": v for k, v in tp.items()},
                           "vocab_size": tok.vocab_size, "n_parametros": model.n_parametros(),
                           "n_train": len(treino), "n_val": len(val)})
        mlflow.set_tags({"git_commit": meta["git_commit"],
                         "dataset_train_sha256": manifest["sha256"]["train"],
                         "tokenizer_sha256": manifest["sha256"]["tokenizer"]})

        loss_inicial = loss_media(model, val, loss_fn, tp["eval_examples"])
        salvar(saida / "initial.pt", model, cfg, {"passo": 0, "loss_val": loss_inicial, **meta})
        hist = [{"passo": 0, "loss_treino": loss_inicial, "loss_val": loss_inicial, "lr": 0.0, "segundos": 0.0}]
        print(f"[{run_name}] parâmetros={model.n_parametros():,} loss inicial val={loss_inicial:.4f} "
              f"(ln|V|={math.log(tok.vocab_size):.4f})", flush=True)
        melhor, passo_melhor, acum, n_acum, inicio = loss_inicial, 0, 0.0, 0, time.time()

        model.train()
        for passo in range(1, tp["max_steps"] + 1):
            lr = lr_no_passo(passo - 1, tp["max_steps"], tp["lr"], tp["min_lr_ratio"])
            for g in optimizer.param_groups:
                g["lr"] = lr
            X, Y = treino.aleatorio(tp["batch_size"], gen)
            X, Y = X.to(device), Y.to(device)
            optimizer.zero_grad(set_to_none=True)                         # 1
            logits = model(X)                                             # 2 forward
            loss = loss_fn(logits.reshape(-1, cfg.vocab_size), Y.reshape(-1))  # 3
            if not torch.isfinite(loss):
                raise RuntimeError("Loss não finita — treino interrompido")
            loss.backward()                                               # 4 gradientes
            norma = torch.nn.utils.clip_grad_norm_(model.parameters(), tp["grad_clip"])
            optimizer.step()                                              # 5 atualização
            acum, n_acum = acum + loss.item(), n_acum + 1

            if passo % tp["eval_interval"] == 0 or passo == tp["max_steps"]:
                lv = loss_media(model, val, loss_fn, tp["eval_examples"])
                h = {"passo": passo, "loss_treino": acum / n_acum, "loss_val": lv, "lr": lr,
                     "norma_gradiente": float(norma), "segundos": round(time.time() - inicio, 1)}
                hist.append(h)
                acum, n_acum = 0.0, 0
                mlflow.log_metrics({"loss_treino": h["loss_treino"], "loss_val": lv, "lr": lr,
                                    "norma_gradiente": h["norma_gradiente"]}, step=passo)
                if lv < melhor:
                    melhor, passo_melhor = lv, passo
                    salvar(saida / "best.pt", model, cfg, {"passo": passo, "loss_val": lv, **meta})
                print(f"[{run_name}] passo {passo:5d} | treino {h['loss_treino']:.4f} | val {lv:.4f} | "
                      f"lr {lr:.2e} | {h['segundos']:.0f}s", flush=True)

        salvar(saida / "last.pt", model, cfg, {"passo": tp["max_steps"], "loss_val": hist[-1]["loss_val"], **meta})
        # loss de validação COMPLETA no melhor checkpoint (critério de seleção entre runs)
        best = torch.load(saida / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(best["modelo"])
        val_completa = loss_media(model, val, loss_fn)
        resumo = {**meta, "run_id": run.info.run_id, "passo_melhor": passo_melhor,
                  "loss_val_subconjunto_melhor": melhor, "loss_val_completa_melhor": val_completa,
                  "perplexidade_val": math.exp(val_completa), "loss_val_inicial": loss_inicial,
                  "segundos_total": round(time.time() - inicio, 1),
                  "best_sha256": sha256_file(saida / "best.pt"), "historico": hist}
        write_json(saida / "resumo.json", resumo)
        plotar(hist, saida / "curvas.png", f"PokEscolha — {run_name}")
        mlflow.log_metrics({"loss_val_completa_melhor": val_completa,
                            "perplexidade_val": math.exp(val_completa), "passo_melhor": passo_melhor})
        mlflow.set_tag("best_checkpoint_sha256", resumo["best_sha256"])
        mlflow.log_artifact(str(saida / "curvas.png"))
        mlflow.log_artifact(str(saida / "resumo.json"))
    print(f"[{run_name}] concluído: melhor passo {passo_melhor}, val completa {val_completa:.4f}", flush=True)
    return resumo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--batch-size", type=int)
    a = ap.parse_args()
    ov = {k: v for k, v in {"lr": a.lr, "max_steps": a.max_steps, "batch_size": a.batch_size}.items() if v is not None}
    treinar(a.run_name, ov)


if __name__ == "__main__":
    main()
