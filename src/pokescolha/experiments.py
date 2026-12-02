"""Etapa 4 — EXPERIMENTOS: 3 runs comparáveis e seleção pela VALIDAÇÃO.

Hipótese: a taxa de aprendizado é o fator mais sensível neste modelo pequeno.
Só a learning rate muda entre as runs; dados, seed, arquitetura, batch e número
de passos ficam iguais, para a comparação ser justa.

O checkpoint vencedor (menor loss de validação completa) é copiado para
models/best.pt junto com o tokenizador. O teste reservado NÃO é usado aqui.

Uso: python -m pokescolha.experiments
"""
from __future__ import annotations

import shutil

from .train import treinar
from .utils import ROOT, load_params, sha256_file, write_json

MODELS = ROOT / "models"


def main():
    exps = load_params()["experiments"]
    resultados = []
    for e in exps:
        r = treinar(e["name"], {"lr": e["lr"]})
        resultados.append({k: r[k] for k in ("run_name", "run_id", "passo_melhor", "loss_val_inicial",
                                              "loss_val_completa_melhor", "perplexidade_val",
                                              "segundos_total", "best_sha256")} | {"lr": e["lr"],
                                              "hipotese": e["hipotese"]})
    vencedor = min(resultados, key=lambda r: r["loss_val_completa_melhor"])
    MODELS.mkdir(exist_ok=True)
    shutil.copy(ROOT / "runs" / vencedor["run_name"] / "best.pt", MODELS / "best.pt")
    shutil.copy(ROOT / "runs" / vencedor["run_name"] / "initial.pt", MODELS / "initial.pt")
    shutil.copy(ROOT / "data" / "curated" / "tokenizer.json", MODELS / "tokenizer.json")
    for r in resultados:
        shutil.copy(ROOT / "runs" / r["run_name"] / "curvas.png",
                    ROOT / "reports" / "figures" / f"curvas_{r['run_name']}.png")
    write_json(ROOT / "reports" / "metrics" / "experimentos.json", {
        "criterio_de_selecao": "menor loss (NLL por token de resposta) na validação completa",
        "runs": resultados,
        "vencedor": vencedor["run_name"],
        "models_best_sha256": sha256_file(MODELS / "best.pt"),
    })
    print("Vencedor:", vencedor["run_name"], vencedor["loss_val_completa_melhor"])


if __name__ == "__main__":
    main()
