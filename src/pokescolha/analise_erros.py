"""Análise qualitativa de erros no TESTE (gera reports/analise_erros.md e .json).

Lê as amostras salvas por evaluate.py — não gera nem consulta nada novo.
Compara com a REFERÊNCIA (saída do especialista para o mesmo pedido), que é o
teto do que a rede pode imitar.
"""
from __future__ import annotations

import re
from collections import Counter

from .dominio import CARACTERISTICAS, POR_NOME
from .formato import interpretar_saida
from .metrics import METRICAS, agregar, avaliar_saida, caracteristica_do_motivo
from .utils import ROOT, read_jsonl, write_json

REPORTS = ROOT / "reports"


def tipos_do_resumo_corretos(texto: str) -> bool | None:
    """O resumo cita os 2 tipos mais frequentes do time (aceita empates)?"""
    est = interpretar_saida(texto)
    if not est["resumo"] or not est["equipe"]:
        return None
    cont = Counter(t for m in est["equipe"] for t in m["tipos"])
    m = re.search(r"(?:base|foco em|centrad[ao] em) (\S+) e (\S+?)[,\s]", est["resumo"])
    if not m:
        return None
    t1, t2 = m.group(1), m.group(2)
    ordenados = [c for _, c in cont.most_common()]
    if len(ordenados) < 2:
        return t1 == t2 == ordenados[0] if ordenados else None
    limiar = sorted(cont.values(), reverse=True)[1]
    aceitaveis = {t for t, c in cont.items() if c >= limiar}
    return t1 in aceitaveis and t2 in aceitaveis and (t1 != t2 or len(aceitaveis) == 1)


def classificar(a: dict) -> list[str]:
    erros = []
    eq = interpretar_saida(a["saida"])["equipe"]
    nomes = [m["pokemon"] for m in eq]
    linhas = [POR_NOME[n]["linha"] for n in nomes if n in POR_NOME]
    if len(set(nomes)) < len(nomes):
        erros.append("pokemon_repetido")
    elif len(set(linhas)) < len(linhas):
        erros.append("mesma_linha_evolutiva")
    for m in eq:
        ch = caracteristica_do_motivo(m["motivo"])
        if ch is not None and ch not in a["chaves"]:
            erros.append("motivo_cita_caracteristica_nao_pedida")
            break
    if a["metricas"]["cobertura"] < 1:
        erros.append("caracteristica_pedida_nao_citada")
    if tipos_do_resumo_corretos(a["saida"]) is False:
        erros.append("resumo_com_tipos_errados")
    principais = Counter(POR_NOME[n]["tipos"][0] for n in nomes if n in POR_NOME)
    if principais and max(principais.values()) > 2:
        erros.append("mais_de_2_do_mesmo_tipo_principal")
    resumo = interpretar_saida(a["saida"])["resumo"] or ""
    citadas = [c["nome"] for c in CARACTERISTICAS.values() if resumo.count(c["nome"]) >= 2]
    if citadas:
        erros.append("resumo_repete_caracteristica")
    return erros


def main():
    sem = read_jsonl(REPORTS / "amostras_test_minigpt_sem_bloqueio.jsonl")
    com = read_jsonl(REPORTS / "amostras_test_minigpt_com_bloqueio.jsonl")
    ref = [avaliar_saida(a["referencia"].replace("###", "").strip(), a["nome"], a["chaves"]) for a in com]

    def taxa_resumo(amostras, campo):
        v = [tipos_do_resumo_corretos(a[campo].replace("###", "")) for a in amostras]
        v = [x for x in v if x is not None]
        return round(100 * sum(v) / len(v), 2)

    # posição em que a 1ª repetição acontece (sem bloqueio)
    posicoes = Counter()
    for a in sem:
        vistos = set()
        for i, m in enumerate(interpretar_saida(a["saida"])["equipe"], 1):
            l = POR_NOME.get(m["pokemon"], {}).get("linha")
            if l in vistos:
                posicoes[i] += 1
                break
            vistos.add(l)

    ref_amostras = [{**a, "saida": a["referencia"].replace("###", "").strip(), "metricas": m}
                    for a, m in zip(com, ref)]
    n_ref_erros = sum(len(classificar(a)) for a in ref_amostras)
    cat_sem = Counter(e for a in sem for e in classificar(a))
    cat_com = Counter(e for a in com for e in classificar(a))
    exemplos = [(a, classificar(a)) for a in com]
    exemplos = [(a, e) for a, e in exemplos if e][:12]
    exemplos_rep = [(a, classificar(a)) for a in sem if {"pokemon_repetido", "mesma_linha_evolutiva"} & set(classificar(a))][:3]

    resumo = {
        "n_teste": len(com),
        "referencia_especialista": agregar(ref),
        "resumo_tipos_corretos_%": {"minigpt_com_bloqueio": taxa_resumo(com, "saida"),
                                     "minigpt_sem_bloqueio": taxa_resumo(sem, "saida"),
                                     "referencia": taxa_resumo(com, "referencia")},
        "categorias_de_erro_sem_bloqueio": dict(cat_sem),
        "categorias_de_erro_com_bloqueio": dict(cat_com),
        "ocorrencias_de_erro_na_referencia": n_ref_erros,
        "posicao_da_primeira_repeticao_sem_bloqueio": dict(sorted(posicoes.items())),
    }
    write_json(REPORTS / "metrics" / "analise_erros.json", resumo)

    def bloco(a, erros):
        return (f"**Pedido:** {a['nome']} — {', '.join(a['caracteristicas'])}  \n**Erros:** {', '.join(erros)}\n\n"
                f"```text\n{a['saida']}\n```\n")

    md = ["# Análise de erros no teste reservado\n",
          f"Gerado por `python -m pokescolha.analise_erros` a partir de {len(com)} pedidos do teste "
          "(combinações de características nunca vistas no treino). Mesma semente e decodificação "
          "(temperatura 0,7, top-k 10) para todos os sistemas.\n",
          "## 1. Quanto a rede se aproxima do especialista que gerou os dados?\n",
          "| Métrica | Referência (especialista) | MiniGPT + bloqueio | MiniGPT só rede |",
          "|---|---:|---:|---:|"]
    av = __import__("json").loads((REPORTS / "metrics" / "avaliacao.json").read_text("utf8"))["tarefa"]["test"]
    for m in METRICAS + ["diversidade_pokedex"]:
        md.append(f"| {m} | {resumo['referencia_especialista'][m]:.1f}% | {av['minigpt_com_bloqueio'][m]:.1f}% | "
                  f"{av['minigpt_sem_bloqueio'][m]:.1f}% |")
    r = resumo["resumo_tipos_corretos_%"]
    md.append(f"| resumo cita os 2 tipos mais frequentes | {r['referencia']:.1f}% | {r['minigpt_com_bloqueio']:.1f}% | "
              f"{r['minigpt_sem_bloqueio']:.1f}% |\n")
    md += ["O especialista atinge 100% em todas as métricas por construção (os dados vêm dele). "
           "A diferença entre a referência e o MiniGPT é o que a rede ainda não aprendeu.\n",
           "## 2. Erro principal: repetição de linha evolutiva (só a rede)\n",
           f"Sem a regra de bloqueio, {200 - int(av['minigpt_sem_bloqueio']['sem_repeticao'] * 2)} de 200 times "
           "repetem um Pokémon ou a linha evolutiva. Categorias: "
           + ", ".join(f"{k} = {v}" for k, v in cat_sem.items()) + ".\n",
           "Posição em que a primeira repetição aparece: "
           + ", ".join(f"{p}ª linha = {n}" for p, n in sorted(posicoes.items()))
           + ". As repetições se concentram no fim do time: quanto mais escolhas a rede precisa "
           "\"lembrar\", mais ela falha. Essa é uma restrição de longo alcance que um modelo de 4 blocos, "
           "treinado por 2.000 passos, ainda não aprendeu por completo. Os dados de treino NUNCA repetem a linha, "
           "então isso é uma limitação de aprendizado, não um defeito dos dados.\n",
           "**Decisão de engenharia:** na aplicação, a regra `bloquear_repeticao` zera a probabilidade dos tokens de "
           "Pokémon de linhas já usadas. Ela é declarada na resposta da API e na interface e pode ser desligada. "
           "As métricas são publicadas com e sem a regra.\n"]
    md += [bloco(a, e) for a, e in exemplos_rep]
    md += ["## 3. Erros que restam com o bloqueio\n",
           "Categorias (em 200 times): " + (", ".join(f"{k} = {v}" for k, v in cat_com.most_common()) or "nenhuma")
           + f". Nas respostas de referência do especialista para os mesmos pedidos: {n_ref_erros} ocorrências.\n",
           "- **característica pedida não citada**: a rede usa uma mesma característica em vários Pokémon e esquece "
           "outra, sobretudo com 5–6 características. O especialista sempre cita todas, então é um erro real da rede.\n",
           "- **motivo com característica não pedida**: troca de frases parecidas (ex.: \"gosto pelo frio\" → "
           "\"gosto pelo calor\") ou uma característica comum no treino que não estava no pedido (ex.: \"carinho\").\n",
           "- **mais de 2 do mesmo tipo principal**: o especialista limita cada tipo principal a 2 Pokémon; a rede "
           "aprendeu essa preferência só em parte (ex.: Kadabra, Mew e Mewtwo, todos Psíquico).\n",
           "- **resumo repete característica**: \"pensada para a inteligência e a inteligência\" — a rede copia a "
           "estrutura do resumo, mas às vezes escolhe a mesma característica duas vezes.\n",
           "- **resumo com tipos errados**: o resumo é escrito depois das 6 linhas e precisa \"contar\" os tipos do "
           "time. A rede acerta o estilo, mas às vezes não a contagem.\n",
           "### Exemplos reais (com bloqueio)\n"]
    md += [bloco(a, e) for a, e in exemplos]
    md += ["## 4. O que eu faria com mais tempo\n",
           "1. Treinar por mais passos ou com um modelo maior (notebook do Colab) e medir se a repetição sem bloqueio cai.\n"
           "2. Gerar mais exemplos com 5 e 6 características, onde a cobertura é menor.\n"
           "3. Adicionar ao treino uma penalidade ou exemplos negativos para repetição (hoje a rede só vê exemplos corretos).\n"]
    (REPORTS / "analise_erros.md").write_text("\n".join(md), "utf8")
    print(resumo)


if __name__ == "__main__":
    main()
