"""Gera a figura comparando as curvas de validação das 3 runs (reports/figures/comparacao_runs.png)."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .utils import ROOT


def main():
    exp = json.loads((ROOT / "reports/metrics/experimentos.json").read_text("utf8"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    for r in exp["runs"]:
        hist = json.loads((ROOT / "runs" / r["run_name"] / "resumo.json").read_text("utf8"))["historico"]
        passos = [h["passo"] for h in hist][1:]
        rot = f"{r['run_name']}" + (" (vencedora)" if r["run_name"] == exp["vencedor"] else "")
        a.plot(passos, [h["loss_val"] for h in hist][1:], marker="o", ms=3, label=rot)
        b.plot(passos, [h["loss_treino"] for h in hist][1:], marker="o", ms=3, label=rot)
    for ax, t in ((a, "Validação"), (b, "Treino")):
        ax.set_title(f"Loss de {t.lower()} por passo")
        ax.set_xlabel("passo")
        ax.set_ylabel("cross-entropy por token de resposta")
        ax.set_yscale("log")
        ax.grid(alpha=.3)
        ax.legend()
    fig.suptitle("PokEscolha — 3 runs comparáveis (só a learning rate muda)")
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/comparacao_runs.png", dpi=130)
    print("ok")


if __name__ == "__main__":
    main()
