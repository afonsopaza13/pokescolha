"""Contrato HTTP: saúde, previsão real e rejeição de entradas inválidas."""
import pytest
from fastapi.testclient import TestClient

from pokescolha.api.main import app


@pytest.fixture(scope="module")
def cliente():
    with TestClient(app) as c:
        yield c


def test_health(cliente):
    r = cliente.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert len(r.json()["checkpoint_sha256"]) == 64


def test_lista_caracteristicas(cliente):
    j = cliente.get("/api/caracteristicas").json()
    assert len(j["personalidade"]) + len(j["interesses"]) == 39


def test_predict_valido(cliente):
    r = cliente.post("/predict", json={"nome": "Afonso", "caracteristicas": ["leal", "ama o mar"], "seed": 7})
    assert r.status_code == 200
    j = r.json()
    assert j["nome"] == "Afonso" and j["tokens_gerados"] > 0
    assert "Afonso" in j["texto"] or j["verificacao"]["nome_copiado"] in (0.0, 1.0)
    assert set(j["origem"]) == {"rede", "regras", "verificacao"}


@pytest.mark.parametrize("corpo", [
    {"nome": "Ana", "caracteristicas": ["corajosa"]},                                   # só 1
    {"nome": "Ana", "caracteristicas": ["a", "b", "c", "d", "e", "f", "g"]},             # 7
    {"nome": "Ana", "caracteristicas": ["corajosa", "voadora"]},                        # desconhecida
    {"nome": "Ana", "caracteristicas": ["corajosa", "corajosa"]},                       # repetida
    {"nome": "   ", "caracteristicas": ["corajosa", "calma"]},                          # nome vazio
    {"nome": "Ana", "caracteristicas": ["corajosa", "calma"], "temperatura": 9},        # fora do intervalo
])
def test_predict_rejeita_entrada_invalida(cliente, corpo):
    assert cliente.post("/predict", json=corpo).status_code == 422


def test_interface_servida(cliente):
    r = cliente.get("/")
    assert r.status_code == 200 and "PokEscolha" in r.text
