"""Checkpoint treinado: recarga consistente e geração reproduzível."""
import pytest
import torch

from pokescolha.generation import carregar_modelo, normalizar_caracteristica
from tests.conftest import ROOT


def test_checkpoint_recarrega_com_mesma_saida():
    m1, _ = carregar_modelo(ROOT / "models/best.pt")
    m2, _ = carregar_modelo(ROOT / "models/best.pt")
    x = torch.randint(0, m1.cfg.vocab_size, (1, 30))
    with torch.no_grad():
        assert torch.equal(m1(x), m2(x))


def test_checkpoint_nao_e_pre_treinado():
    ckpt = torch.load(ROOT / "models/best.pt", map_location="cpu", weights_only=True)
    assert ckpt["pesos_pre_treinados"] is False


def test_mesma_semente_mesma_resposta(sistema):
    a = sistema.montar_equipe("Ana", ["corajosa", "ama o mar"], seed=123)
    b = sistema.montar_equipe("Ana", ["corajosa", "ama o mar"], seed=123)
    assert a["texto"] == b["texto"]


def test_resposta_tem_6_pokemon_validos(sistema):
    r = sistema.montar_equipe("Afonso", ["leal", "aventureiro", "ama o mar"], seed=1)
    assert r["verificacao"]["formato"] == 1.0
    assert r["verificacao"]["nomes_validos"] == 1.0


def test_normalizacao_de_caracteristicas():
    assert normalizar_caracteristica(" Gosta de DRAGOES ") == "gosta de dragões"
    assert normalizar_caracteristica("voadora") is None


def test_entrada_invalida(sistema):
    with pytest.raises(ValueError):
        sistema.montar_equipe("Ana", ["corajosa"])
