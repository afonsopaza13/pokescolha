"""API HTTP do PokEscolha (FastAPI) + interface web.

Endpoints:
  GET  /                    interface web (web/index.html)
  GET  /health              saúde: modelo carregado, hash do checkpoint
  GET  /api/caracteristicas lista das 39 características aceitas
  GET  /api/info            ficha do modelo e métricas registradas
  POST /predict             monta um time (contrato validado pelo Pydantic)
  GET  /docs                documentação interativa (Swagger)

Iniciar: uvicorn pokescolha.api.main:app --port 8000
"""
from __future__ import annotations

import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from ..generation import PokEscolha, caracteristicas_disponiveis, normalizar_caracteristica
from ..utils import ROOT, sha256_file

CHECKPOINT = Path(os.environ.get("POKESCOLHA_CHECKPOINT", ROOT / "models" / "best.pt"))
TOKENIZER = Path(os.environ.get("POKESCOLHA_TOKENIZER", ROOT / "models" / "tokenizer.json"))
WEB = ROOT / "web"
estado: dict = {}
trava = threading.Lock()   # o modelo atende uma geração por vez (CPU)


@asynccontextmanager
async def lifespan(app: FastAPI):
    torch.set_num_threads(int(os.environ.get("POKESCOLHA_THREADS", "2")))
    estado["sistema"] = PokEscolha(CHECKPOINT, TOKENIZER)   # carrega UMA vez
    estado["sha256"] = sha256_file(CHECKPOINT)
    yield
    estado.clear()


app = FastAPI(title="PokEscolha API", version="1.0.0", lifespan=lifespan,
              description="MiniGPT treinado do zero que monta um time de 6 Pokémon a partir do nome "
                          "e de 2 a 6 características de uma pessoa.")


class Pedido(BaseModel):
    nome: str = Field(..., min_length=1, max_length=40, examples=["Afonso"])
    caracteristicas: list[str] = Field(..., min_length=2, max_length=6,
                                       examples=[["leal", "aventureiro", "ama o mar"]])
    temperatura: float = Field(0.7, ge=0.1, le=1.5)
    top_k: int = Field(10, ge=1, le=50)
    bloquear_repeticao: bool = True
    seed: int | None = Field(None, ge=0, le=2**31 - 1)

    @field_validator("nome")
    @classmethod
    def nome_valido(cls, v: str) -> str:
        v = " ".join(v.split())
        if not v or not any(c.isalpha() for c in v):
            raise ValueError("o nome precisa conter letras")
        return v

    @field_validator("caracteristicas")
    @classmethod
    def caracteristicas_validas(cls, v: list[str]) -> list[str]:
        normalizadas = [normalizar_caracteristica(c) for c in v]
        desconhecidas = [c for c, n in zip(v, normalizadas) if n is None]
        if desconhecidas:
            raise ValueError(f"características desconhecidas: {desconhecidas}. Consulte /api/caracteristicas")
        if len(set(normalizadas)) != len(normalizadas):
            raise ValueError("características repetidas")
        return normalizadas


@app.get("/health")
def health():
    s = estado.get("sistema")
    return {"status": "ok" if s else "carregando", "modelo": CHECKPOINT.name,
            "checkpoint_sha256": estado.get("sha256"),
            "parametros": s.model.n_parametros() if s else None,
            "run": s.ckpt.get("run_name") if s else None}


@app.get("/api/caracteristicas")
def listar_caracteristicas():
    return caracteristicas_disponiveis()


@app.get("/api/info")
def info():
    s = estado["sistema"]
    def ler(nome):
        p = ROOT / "reports" / "metrics" / nome
        return json.loads(p.read_text("utf8")) if p.exists() else None
    av = ler("avaliacao.json")
    return {
        "modelo": {"arquitetura": "Transformer causal (decoder-only), atenção implementada à mão",
                   **s.model.cfg.to_dict(), "parametros": s.model.n_parametros(),
                   "run": s.ckpt.get("run_name"), "passo": s.ckpt.get("passo"),
                   "loss_val": s.ckpt.get("loss_val"), "pesos_pre_treinados": False},
        "tokenizador": {"vocab_size": s.tok.vocab_size, "palavras": len(s.tok.palavras),
                        "caracteres": len(s.tok.chars)},
        "teste": av["tarefa"]["test"] if av else None,
        "linguagem": av["linguagem"] if av else None,
    }


@app.post("/predict")
def predict(p: Pedido):
    s = estado["sistema"]
    try:
        with trava:
            r = s.montar_equipe(p.nome, p.caracteristicas, p.temperatura, p.top_k,
                                p.bloquear_repeticao, p.seed)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    r["origem"] = {
        "rede": "Todo o texto (Pokémon, tipos, motivos e resumo) foi gerado token a token pelos pesos treinados.",
        "regras": (["bloqueio de linha evolutiva repetida durante a amostragem"] if p.bloquear_repeticao else [])
                  + [f"amostragem com temperatura {p.temperatura} e top-k {p.top_k}"],
        "verificacao": "As marcações de verificação conferem o texto contra a Pokédex; não alteram a resposta.",
    }
    return r


@app.get("/", include_in_schema=False)
def pagina():
    return FileResponse(WEB / "index.html")


app.mount("/static", StaticFiles(directory=WEB), name="static")
