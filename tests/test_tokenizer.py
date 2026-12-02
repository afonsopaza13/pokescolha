"""Tokenizador: ida e volta sem perda e nomes inéditos soletrados."""
from pokescolha.formato import prompt


def test_roundtrip(tok):
    texto = prompt("Afonso", ["leal", "ama o mar"]) + "1. Pela lealdade de Afonso: Arcanine (Fogo)\n###\n"
    assert tok.decode(tok.encode(texto)) == texto


def test_nome_inedito_vira_caracteres(tok):
    ids = tok.encode(" Zyxwenaldo")
    assert all(i >= len(tok.palavras) for i in ids)   # nenhum token-palavra
    assert tok.decode(ids) == " Zyxwenaldo"


def test_pokemon_sao_tokens_unicos(tok):
    assert len(tok.encode(" Pikachu")) == 1


def test_limpar_remove_caracteres_desconhecidos(tok):
    assert tok.limpar("Muñoz😀") == "Munoz"
