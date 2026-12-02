"""Métricas da tarefa: conferem um time gerado contra a Pokédex e as regras.

Baseadas em `avaliar_saida` do script original do autor. São verificações
automáticas, não opinião humana:
  formato         — exatamente 6 linhas "N. motivo: Pokémon (Tipos)"
  nomes_validos   — fração de Pokémon que existem na Pokédex Gen 1
  tipos_corretos  — fração de Pokémon válidos com os tipos certos
  sem_repeticao   — nenhuma linha evolutiva repetida no time
  motivo_coerente — motivos que citam uma característica PEDIDA e cujo
                    Pokémon tem afinidade com ela (regra do especialista)
  nome_copiado    — o nome da pessoa aparece corretamente no texto
  cobertura       — fração das características pedidas citadas nos motivos
  resumo          — existe uma linha "Resumo:"
"""
from __future__ import annotations

from .dominio import CARACTERISTICAS, POR_NOME
from .formato import PADRAO_LINHA
from .gerador import pontuar

NOMES_CARACT = sorted(((c["nome"], k) for k, c in CARACTERISTICAS.items()), key=lambda x: -len(x[0]))
METRICAS = ["formato", "nomes_validos", "tipos_corretos", "sem_repeticao", "motivo_coerente",
            "nome_copiado", "cobertura", "resumo"]


def caracteristica_do_motivo(motivo: str) -> str | None:
    for frase, chave in NOMES_CARACT:
        if frase in motivo:
            return chave
    return None


def avaliar_saida(texto: str, nome: str, chaves: list[str]) -> dict:
    linhas = [m for m in (PADRAO_LINHA.match(l.strip()) for l in texto.splitlines()) if m]
    r = {"formato": float(len(linhas) == 6)}
    validos = [m for m in linhas if m.group(3) in POR_NOME]
    r["nomes_validos"] = len(validos) / max(len(linhas), 1)
    r["tipos_corretos"] = (sum("/".join(POR_NOME[m.group(3)]["tipos"]) == m.group(4) for m in validos)
                           / max(len(validos), 1))
    linhas_evo = [POR_NOME[m.group(3)]["linha"] for m in validos]
    r["sem_repeticao"] = float(len(linhas_evo) == len(set(linhas_evo)) and len(linhas) > 0)
    coerentes, citados, citadas = 0, 0, set()
    for m in validos:
        chave = caracteristica_do_motivo(m.group(2))
        if chave is not None:
            citados += 1
            citadas.add(chave)
            coerentes += (chave in chaves) and pontuar(POR_NOME[m.group(3)], chave) > 0
    r["motivo_coerente"] = coerentes / max(citados, 1)
    r["nome_copiado"] = float(bool(nome) and texto.count(nome) >= 1)
    r["cobertura"] = len(citadas & set(chaves)) / len(chaves)
    r["resumo"] = float(any(l.startswith("Resumo:") for l in texto.splitlines()))
    r["pokemons"] = [m.group(3) for m in validos]
    return r


def agregar(resultados: list[dict]) -> dict:
    agg = {m: round(100 * sum(r[m] for r in resultados) / len(resultados), 2) for m in METRICAS}
    todos = {p for r in resultados for p in r["pokemons"]}
    agg["diversidade_pokedex"] = round(100 * len(todos) / len(POR_NOME), 2)
    agg["n"] = len(resultados)
    return agg
