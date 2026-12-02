"""Métricas da tarefa aplicadas a respostas conhecidas."""
from pokescolha.metrics import avaliar_saida

BOA = """1. Pela coragem de Ana: Charizard (Fogo/Voador)
2. Pelo amor pelo mar de Ana: Lapras (Água/Gelo)
3. Refletindo a coragem: Arcanine (Fogo)
4. Pelo amor pelo mar: Starmie (Água/Psíquico)
5. Para equilibrar os tipos: Jolteon (Elétrico)
6. Combinando com a coragem de Ana: Dragonite (Dragão/Voador)
Resumo: a equipe de Ana tem base Fogo e Água."""


def test_resposta_correta_pontua_maximo():
    r = avaliar_saida(BOA, "Ana", ["corajoso", "mar"])
    for k in ("formato", "nomes_validos", "tipos_corretos", "sem_repeticao", "motivo_coerente", "cobertura", "resumo"):
        assert r[k] == 1.0, k


def test_detecta_erros():
    ruim = BOA.replace("Lapras (Água/Gelo)", "Lapras (Fogo)").replace("Jolteon", "Pikachuzão")
    r = avaliar_saida(ruim, "Ana", ["corajoso", "mar"])
    assert r["tipos_corretos"] < 1 and r["nomes_validos"] < 1


def test_repeticao_de_linha_evolutiva():
    r = avaliar_saida(BOA.replace("Arcanine (Fogo)", "Charmander (Fogo)"), "Ana", ["corajoso", "mar"])
    assert r["sem_repeticao"] == 0.0
