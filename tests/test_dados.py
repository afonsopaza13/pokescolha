"""Qualidade dos dados: padronização, validação de esquema e split sem vazamento."""
import copy
import json
import random

import pytest

from pokescolha.data.curate import grupo, split_do_grupo
from pokescolha.data.prepare import padronizar, validar
from pokescolha.gerador import Especialista
from tests.conftest import ROOT


@pytest.fixture(scope="module")
def registro():
    reg = Especialista(calibrar=False).gerar_registro(random.Random(7))
    return {"id": "x", "exportado_em": "2026-11-01", **reg}


def test_registro_valido_passa(registro):
    assert validar(padronizar(registro)) is None


def test_padronizacao_corrige_espacos_e_caixa(registro):
    sujo = copy.deepcopy(registro)
    sujo["nome"] = "  " + sujo["nome"] + " "
    sujo["caracteristicas"] = [" " + c.upper() + "  " for c in sujo["caracteristicas"]]
    assert validar(padronizar(sujo)) is None


@pytest.mark.parametrize("defeito,esperado", [
    (lambda r: r.update(nome=""), "nome_vazio"),
    (lambda r: r["equipe"][0].update(pokemon="Missingno"), "pokemon_inexistente"),
    (lambda r: r["equipe"][0].update(tipos=["Gelo"]), "tipos_divergentes"),
    (lambda r: r.update(caracteristicas=["voadora"] + r["caracteristicas"][1:]), "caracteristica_desconhecida"),
    (lambda r: r["equipe"].pop(), "equipe_incompleta"),
])
def test_defeitos_vao_para_quarentena(registro, defeito, esperado):
    r = copy.deepcopy(registro)
    defeito(r)
    assert validar(padronizar(r)) == esperado


def test_split_por_grupo_e_deterministico():
    a = {"chaves": ["calmo", "mar"]}
    b = {"chaves": ["mar", "calmo"]}          # mesma combinação, outra ordem
    assert grupo(a) == grupo(b)
    assert split_do_grupo(grupo(a), 42, .1, .1) == split_do_grupo(grupo(b), 42, .1, .1)


@pytest.mark.skipif(not (ROOT / "data/curated/train.jsonl").exists(), reason="rode `dvc repro` para gerar os dados")
def test_splits_curados_sem_vazamento():
    from pokescolha.utils import read_jsonl
    s = {n: read_jsonl(ROOT / f"data/curated/{n}.jsonl") for n in ("train", "validation", "test")}
    g = {n: {r["grupo"] for r in rs} for n, rs in s.items()}
    assert not g["train"] & g["validation"] and not g["train"] & g["test"] and not g["validation"] & g["test"]
    reservados = set(json.loads((ROOT / "data/curated/manifest.json").read_text("utf8"))["nomes_reservados_ao_teste"])
    assert not any(r["nome"] in reservados for r in s["train"] + s["validation"])
