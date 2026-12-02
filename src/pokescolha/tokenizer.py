"""Tokenizador híbrido palavra + caractere (treinado só com o conjunto de treino).

* Palavras frequentes no TREINO (>= min_freq) viram um único token, incluindo o
  espaço anterior (ex.: " Pikachu", " gosta").
* Todo o resto é soletrado caractere a caractere. Assim, qualquer nome de
  pessoa (inclusive inédito) pode ser escrito, e nomes de pessoas nunca viram
  tokens próprios: o modelo precisa copiá-los letra a letra.
"""
from __future__ import annotations

import json
import re
import string
import unicodedata
from collections import Counter
from pathlib import Path

LETRAS = "A-Za-zÀ-ÖØ-öø-ÿ♀♂'"
PEDACOS = re.compile(rf"\n| ?[{LETRAS}]+| ?\d+| ?[^\s{LETRAS}\d]|\s")
EXTRAS = set(string.ascii_letters) | set(string.digits) | set("áàâãéêíóôõúüçÁÀÂÃÉÊÍÓÔÕÚÜÇ .,:;!?()/-'\n♀♂#")


class Tokenizador:
    def __init__(self, palavras: list[str], chars: list[str]):
        self.palavras = list(palavras)
        self.chars = list(chars)
        self.itos = self.palavras + self.chars
        self.id_palavra = {p: i for i, p in enumerate(self.palavras)}
        self.id_char = {c: len(self.palavras) + i for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @classmethod
    def treinar(cls, textos_treino: list[str], min_freq: int, excluir: set[str]) -> "Tokenizador":
        freq = Counter(p for t in textos_treino for p in PEDACOS.findall(t))
        palavras = sorted(p for p, n in freq.items() if n >= min_freq and p.strip() not in excluir
                          and len(p.strip()) > 1)
        chars = sorted({c for t in textos_treino for c in t} | EXTRAS)
        return cls(palavras, chars)

    def encode(self, s: str) -> list[int]:
        ids = []
        for pedaco in PEDACOS.findall(s):
            if pedaco in self.id_palavra:
                ids.append(self.id_palavra[pedaco])
            else:
                for c in pedaco:
                    if c not in self.id_char:
                        raise ValueError(f"Caractere fora do vocabulário: {c!r}")
                    ids.append(self.id_char[c])
        return ids

    def decode(self, ids) -> str:
        return "".join(self.itos[i] for i in ids)

    def limpar(self, texto: str) -> str:
        """Remove/normaliza caracteres que o vocabulário não conhece (ex.: 'ñ' → 'n')."""
        saida = []
        for ch in texto:
            if ch in self.id_char:
                saida.append(ch)
            else:
                base = unicodedata.normalize("NFD", ch)[0]
                if base in self.id_char:
                    saida.append(base)
        return "".join(saida)

    def salvar(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"palavras": self.palavras, "chars": self.chars},
                                         ensure_ascii=False, indent=0), "utf8")

    @classmethod
    def carregar(cls, path: Path) -> "Tokenizador":
        d = json.loads(Path(path).read_text("utf8"))
        return cls(d["palavras"], d["chars"])
