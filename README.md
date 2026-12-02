# PokEscolha — um MiniGPT que monta o seu time Pokémon

**Autor:** Afonso da Paz Brito Júnior · 3º período · Tecnólogo em Inteligência Artificial · PIT — Piauí Instituto de Tecnologia
**Disciplinas:** Big Data e Engenharia de Dados / MLOps e Implantação de Modelos (Prof. Gabriel Alencar) · Redes Neurais e Deep Learning (Prof. Hendrick Maia)

Você informa o **nome** e de **2 a 6 características** pré-definidas (personalidade e interesses). Um **Transformer causal treinado do zero** gera, token a token, um time de **6 Pokémon da 1ª geração**, com o motivo de cada escolha e um resumo.

```text
Nome: Afonso
Características: leal, carinhoso, aventureiro, ama o mar, ama animais, gosta de história
Equipe:
1. Pela lealdade de Afonso: Arcanine (Fogo)
2. Pelo carinho de Afonso: Chansey (Normal)
3. Combinando com o espírito aventureiro de Afonso: Fearow (Normal/Voador)
4. Pelo amor pelos animais de Afonso: Ponyta (Fogo)
5. Refletindo o amor pelos animais: Persian (Normal)
6. Combinando com o interesse por história de Afonso: Omanyte (Pedra/Água)
Resumo: Um time com foco em Normal e Fogo para traduzir a lealdade e o carinho de Afonso.
```
*Saída real do modelo entregue (semente 42). Repare que "ama o mar" ficou sem Pokémon: é um dos erros analisados na §7.*

**Resumo dos resultados no teste reservado** (200 pedidos com combinações de características nunca vistas no treino): formato, Pokémon existentes e tipos corretos em **100%**, motivos coerentes com o pedido em **99,8%**, características pedidas citadas em **98,5%**. Sem a regra de bloqueio, só **39,5%** dos times saem sem repetir a linha evolutiva: essa é a principal limitação aprendida (§7).

---

## Sumário
1. [Problema e usuário](#1-problema-e-usuário)
2. [Dados — Big Data e Engenharia de Dados](#2-dados--big-data-e-engenharia-de-dados)
3. [Baselines](#3-baselines)
4. [Arquitetura neural](#4-arquitetura-neural)
5. [Treinamento](#5-treinamento)
6. [Experimentos (MLflow)](#6-experimentos-mlflow)
7. [Avaliação no teste reservado](#7-avaliação-no-teste-reservado)
8. [MLOps](#8-mlops)
9. [Como executar](#9-como-executar)
10. [Limitações e uso responsável](#10-limitações-e-uso-responsável)
11. [Estrutura do repositório](#11-estrutura-do-repositório)

---

## 1. Problema e usuário

| | |
|---|---|
| **Usuário** | Fãs e jogadores iniciantes que querem um time com "a sua cara", sem conhecer as 151 espécies. |
| **Entrada** | Nome (1–40 caracteres) + 2 a 6 das 39 características (22 de personalidade, 17 de interesses). |
| **Saída** | 6 linhas `N. motivo: Pokémon (Tipos)` + `Resumo:`. |
| **Erro caro** | Pokémon inexistente, tipo errado, repetição no time, ou motivo que não tem a ver com o que a pessoa pediu. |
| **Métricas** | Linguagem: NLL e perplexidade por token de resposta. Tarefa: formato, Pokémon válidos, tipos corretos, sem repetição, motivo coerente, cobertura e diversidade (`src/pokescolha/metrics.py`). |
| **Trilha do tutorial** | E — NLP generativo (tokenizador próprio + Transformer causal). |

## 2. Dados — Big Data e Engenharia de Dados

### 2.1 Origem
Os dados são **sintéticos**. Um **simulador do sistema-fonte** (`src/pokescolha/gerador.py`) aplica regras autorais sobre a Pokédex da 1ª geração (`dominio.py`: tipos, linha evolutiva, estágio final, lendários, 18 tags e 39 características). Para cada pedido, o "especialista" sorteia Pokémon com peso maior para os que combinam com cada característica, limita 2 Pokémon por tipo principal, não repete linha evolutiva e equilibra a popularidade. **A rede nunca vê essas regras**: aprende apenas com os textos exportados.

O simulador também injeta, de propósito e de forma documentada, **defeitos típicos de exportação**: 2% dos registros com espaços extras, caixa alta, nome vazio ou Pokémon inexistente ("Missingno"), e 1% de reenvios duplicados. Assim a camada de limpeza tem problemas reais para tratar.

### 2.2 Os 5 Vs

| V | No PokEscolha |
|---|---|
| **Volume** | 30.284 registros brutos (≈31 MB em JSON Lines), 3,9 milhões de tokens de treino. Cabe em memória; Python puro basta. |
| **Velocidade** | **Batch**: 6 lotes diários (`lote_0001…0006.jsonl`). Não há eventos em tempo real, então streaming não se justifica. |
| **Variedade** | JSON estruturado (nome, gênero, chaves, características, equipe com tipos e motivos) → texto para o modelo. |
| **Veracidade** | 307 registros inválidos (nome vazio, Pokémon inexistente) e 279 duplicatas encontrados e tratados (§2.4). |
| **Valor** | Recomendação personalizada e explicada em linguagem natural; demonstra o ciclo completo de uma IA generativa. |

### 2.3 Pipeline em camadas

```mermaid
flowchart LR
  F[Simulador do<br>sistema-fonte] -->|ingest.py<br>6 lotes batch| R[(RAW / Bronze<br>data/raw<br>imutável)]
  R -->|prepare.py<br>padroniza · valida · deduplica| P[(PROCESSED / Silver<br>data/processed<br>+ quarentena)]
  P -->|curate.py<br>split por grupo · texto · tokenizador| C[(CURATED / Gold<br>train/validation/test.jsonl)]
  C -->|dataset.py| D[Lotes X, Y] --> M[MiniGPT]
```

* **RAW** — gravado exatamente como chegou. A ingestão é **idempotente**: um lote já registrado com o mesmo SHA-256 é ignorado, e um lote alterado faz a ingestão falhar (`data/raw/_ingestao.json`).
* **PROCESSED** — remove espaços, normaliza a caixa e valida o esquema: nome, 2–6 características coerentes com as chaves, 6 Pokémon existentes, tipos iguais aos da Pokédex e sem repetir linha evolutiva. Registros inválidos vão para a **quarentena**: não são apagados nem "consertados" por suposição.
* **CURATED** — splits, texto no formato final e tokenizador. O manifesto (`data/curated/manifest.json`) guarda contagens, hashes, a distribuição do número de características e as checagens de vazamento.

### 2.4 Qualidade (`reports/metrics/qualidade.json`)

| Etapa | Registros |
|---|---:|
| RAW (6 lotes) | 30.284 |
| Padronizados (espaços/caixa) | 312 |
| Quarentena: nome vazio | 155 |
| Quarentena: Pokémon inexistente | 152 |
| Duplicatas removidas | 279 |
| **PROCESSED** | **29.698** (perda de 1,9%) |

### 2.5 Split sem vazamento

| Split | Registros | Combinações únicas |
|---|---:|---:|
| Treino | 22.458 | 15.563 |
| Validação | 2.760 | 1.954 |
| Teste reservado | 3.058 | 2.004 |

* **Split por grupo**: o grupo é o *conjunto* de características (sem ordem). A mesma combinação nunca aparece em dois splits, então validação e teste medem generalização para pedidos novos.
* **Nomes reservados**: 16 nomes de pessoas só aparecem no teste (1.422 registros de treino e validação com esses nomes foram descartados).
* **Tokenizador ajustado só no treino.**
* Tudo isso é verificado por `assert`s em `curate.py` e por `tests/test_dados.py`.

### 2.6 Governança e escala
Fonte, licença, seeds, hashes SHA-256 e regras ficam no manifesto e no `dvc.lock`. **Não há dados pessoais**: os nomes vêm de listas genéricas ou de sílabas aleatórias. Se o volume crescer 100×: lotes particionados por data em Parquet, preparação em PySpark e, se a chegada virar contínua, ingestão por Kafka. **Essas ferramentas não foram implementadas**, porque o volume atual não as justifica.

## 3. Baselines
Todos são avaliados com as mesmas métricas e os mesmos 200 pedidos do teste (§7):
* **Bigrama** (n-gram de tokens, suavização add-k, ajustado no treino): o baseline de linguagem sugerido pelo tutorial.
* **Aleatório válido**: 6 Pokémon reais e distintos, com o motivo citando uma característica pedida qualquer. Acerta o formato por construção.
* **Popularidade condicionada**: para cada característica, o Pokémon mais associado a ela no treino. É forte em coerência e fraco em diversidade.

## 4. Arquitetura neural
`src/pokescolha/model.py` segue a estrutura da aula *Construindo um MiniGPT do zero*: `Head` → `MultiHeadAttention` → `FeedForward` → `TransformerBlock` → `MiniGPT`. A **atenção é implementada à mão**:

```
A = softmax( Q·Kᵀ / √d_head  +  máscara causal (−∞ acima da diagonal) ) ;  saída = A·V
```

| Componente | Configuração | Parâmetros |
|---|---|---:|
| Embedding de token | 420 × 128 | 53.760 |
| Embedding de posição | 256 × 128 | 32.768 |
| 4 blocos (LN → atenção 4 cabeças → residual; LN → FFN 128→512→128 GELU → residual) | 197.888 por bloco | 791.552 |
| LayerNorm final + `lm_head` (128 → 420) | | 54.436 |
| **Total (todos treinados do zero)** | | **932.516** |

Shapes: `idx (B, T)` → `(B, T, 128)` → `logits (B, T, 420)`. Os pesos começam aleatórios (normal, σ = 0,02). Prova disso: a loss inicial na validação foi **6,07 ≈ ln 420 = 6,04**, o valor de um chute uniforme.

**Tokenizador híbrido** (`tokenizer.py`): as palavras que aparecem ≥ 100 vezes no treino viram um token (316 palavras, como " Pikachu" e " gosta"); o resto é soletrado por caractere (104 caracteres). Nomes de pessoas **nunca** viram tokens próprios, então o modelo precisa copiá-los letra a letra, inclusive nomes que nunca viu.

## 5. Treinamento
`src/pokescolha/train.py` — previsão do próximo token, `Y_t = X_{t+1}`, com **loss só nos tokens da resposta** (o prompt recebe alvo −100).

| Hiperparâmetro | Valor |
|---|---|
| Otimizador | AdamW (weight decay 0,01) |
| Learning rate | aquecimento linear de 100 passos + cosseno até 10% da LR |
| Batch / passos | 32 sequências · 2.000 passos (~2,8 épocas) |
| Regularização | dropout 0,1 · clipping da norma do gradiente em 1,0 |
| Seed | 1337 (dados: 42) |
| Hardware | CPU, 2 threads, ~19 min por run |
| Checkpoint | `best.pt` pela menor loss de validação (avaliada a cada 250 passos) |

O ciclo `zero_grad → forward → loss → backward → step` está comentado com 1 a 5 no laço principal.

## 6. Experimentos (MLflow)
Hipótese: em um modelo pequeno, a learning rate é o fator mais sensível. **Só a LR muda** entre as runs; dados, seed, arquitetura, batch e passos ficam iguais.

| Run | LR | Loss val. (completa) | Perplexidade val. | Hipótese → resultado |
|---|---:|---:|---:|---|
| `lr_3e-4` | 3e-4 | 0,3757 | 1,456 | LR da aula: estável, mas **lenta** — ainda caindo no passo 2.000 |
| `lr_1e-3` | 1e-3 | 0,2334 | 1,263 | intermediária: boa |
| **`lr_3e-3`** | 3e-3 | **0,2257** | **1,253** | **vencedora**. Esperávamos instabilidade, mas aquecimento + clipping + cosseno mantiveram a estabilidade |

![Comparação das runs](reports/figures/comparacao_runs.png)

Nas três runs, o melhor checkpoint foi o último (passo 2.000): **não houve overfitting**. A loss de validação continua caindo, então o modelo ainda tem espaço para treinar mais. A loss de treino aparece acima da de validação porque é a média do intervalo (inclui passos anteriores) e usa dropout. Evidências: `mlflow.db` (abra com `mlflow ui`), `reports/metrics/mlflow_runs.csv`, `reports/metrics/experimentos.json` e `reports/figures/curvas_*.png`.

## 7. Avaliação no teste reservado
Protocolo (`reports/metrics/protocolo.json`): o checkpoint foi **congelado** (SHA-256 `28fa215d…`) e o teste foi aberto **uma vez** depois da seleção pela validação. Os 200 pedidos são sorteados com a mesma semente para todos os sistemas, com temperatura 0,7 e top-k 10.

**Linguagem** (NLL por token de resposta, teste completo com 3.058 exemplos):

| Modelo | NLL | Perplexidade |
|---|---:|---:|
| MiniGPT antes do treino | 6,072 | 433,5 |
| Baseline bigrama | 1,635 | 5,13 |
| **MiniGPT treinado** | **0,227** | **1,255** |

**Tarefa** (`reports/metrics/avaliacao.json`):

| Sistema | Formato | Tipos corretos | Sem repetição | Motivo coerente | Cobertura | Diversidade |
|---|---:|---:|---:|---:|---:|---:|
| **MiniGPT + bloqueio** (aplicação) | 100% | 100% | 100% | **99,8%** | **98,5%** | 99,3% |
| MiniGPT, só a rede | 100% | 100% | **39,5%** | 99,6% | 98,1% | 97,3% |
| Baseline popularidade | 100% | 100% | 100% | 100% | 100% | 62,9% |
| Baseline aleatório válido | 100% | 100% | 100% | 15,8% | 84,9% | 100% |
| Baseline bigrama | 1% | 0,5% | 68,5% | 0,8% | 0,4% | 4,6% |
| MiniGPT antes do treino (20 pedidos) | 0% | 0% | 0% | 0% | 0% | 0% |

**Como ler:** a rede supera com folga o bigrama e o aleatório. A **popularidade** é um baseline forte e determinístico: acerta a coerência por construção, mas sempre recomenda os mesmos Pokémon (63% da Pokédex). O MiniGPT chega perto dela em coerência e usa 99% da Pokédex, porque imita a variedade do especialista.

**Recortes do teste (com bloqueio):** a cobertura cai com o número de características (100% com 2 ou 3, 93,1% com 6). Nos 14 pedidos com **nomes de pessoas nunca vistos** no treino, o nome foi copiado corretamente em 100% e a coerência foi de 98,8%.

**Análise de erros** (`reports/analise_erros.md`, com exemplos reais):
* **Repetição sem bloqueio** — 121 de 200 times repetem um Pokémon ou a linha evolutiva; em 86% desses casos, a primeira repetição aparece da 4ª linha em diante. A rede ainda não aprendeu a "lembrar" todas as escolhas anteriores. Os dados de treino nunca repetem, então é uma limitação de aprendizado. **Decisão:** a aplicação usa a regra `bloquear_repeticao`, declarada na resposta e desligável.
* **Erros que restam com o bloqueio** (em 200 times): resumo que repete a mesma característica (57), mais de 2 Pokémon do mesmo tipo principal (36), resumo com tipos que não são os mais frequentes do time (36), característica pedida não citada (15), motivo com característica não pedida (2). Nas respostas do especialista para os mesmos pedidos: 0 ocorrências.

## 8. MLOps

| Prática | Implementação | Evidência |
|---|---|---|
| Git | Histórico por etapa (dados → modelo → treino → avaliação → produto) | `git log --oneline` |
| Ambiente | `requirements.txt` (completo), `requirements-api.txt` (serving), `pyproject.toml` | — |
| DVC | Pipeline `ingest → prepare → curate → experiments → evaluate` com params e hashes | `dvc.yaml`, `dvc.lock`, `dvc dag` |
| MLflow | 3 runs com parâmetros, métricas por passo, tags (commit, hash do dataset e do checkpoint) e curvas | `mlflow.db`, `mlflow_runs.csv` |
| Testes | 37 testes: dados, quarentena, split, tokenizador, máscara causal, gradientes, ln\|V\|, métricas, recarga do checkpoint, reprodutibilidade, contrato da API | `pytest -q` |
| API | FastAPI: `/predict`, `/health`, `/api/caracteristicas`, `/api/info`, `/docs`; entrada validada pelo Pydantic | `src/pokescolha/api/main.py` |
| Interface | Página web servida pela API, que mostra o que é rede e o que é regra | `web/index.html` |
| Docker | `python:3.12-slim`, PyTorch CPU, usuário sem root, HEALTHCHECK | `Dockerfile` |

**Git × DVC:** o Git versiona código, parâmetros, `dvc.yaml`, `dvc.lock`, o checkpoint (3,8 MB) e os relatórios. O DVC registra os hashes de `data/raw`, `data/processed` e `data/curated`, que ficam **fora do Git** e são recriados de forma determinística com `dvc repro`: o resultado tem o mesmo md5 registrado em `dvc.lock`. Num projeto com dados reais e grandes, eu configuraria um `dvc remote` (S3 ou Google Drive) e usaria `dvc push`/`dvc pull`.

**Rastreabilidade:** `models/best.pt` → `run_name = lr_3e-3` → run no MLflow (tag `best_checkpoint_sha256`) → tags `git_commit` e `dataset_train_sha256` → `dvc.lock`.

> **Rastreabilidade do commit:** as runs do MLflow e o `models/best.pt` registram o hash de commit do ambiente de treino (`057fc4d`). O código correspondente neste repositório é o do commit `build: dependências, pipeline DVC e Dockerfile de inferência`.

> Observação honesta: depois das runs, `train.py` ganhou suporte opcional a GPU (commit `feat(treino): suporte automático a GPU…`). Em CPU, o cálculo é idêntico. O `dvc.lock` registra a versão atual do arquivo.

## 9. Como executar

### 9.1 Docker — o jeito mais simples (Windows, Linux ou macOS)
Com o [Docker Desktop](https://www.docker.com/products/docker-desktop/) aberto, na pasta do projeto:
```bash
docker build -t pokescolha:1.0 .
docker run --rm -p 8000:8000 pokescolha:1.0
```
Abra **http://localhost:8000** (interface), **http://localhost:8000/docs** (API) e **http://localhost:8000/health**.

### 9.2 Sem Docker (Windows PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
uvicorn pokescolha.api.main:app --port 8000
```
No Linux/macOS: `python3 -m venv .venv && source .venv/bin/activate` e os mesmos comandos de `pip`.

### 9.3 Exemplo de chamada à API
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"nome": "Afonso", "caracteristicas": ["leal", "aventureiro", "ama o mar"], "seed": 42}'
```
Campos opcionais: `temperatura` (0,1–1,5; padrão 0,7), `top_k` (1–50; padrão 10), `bloquear_repeticao` (padrão `true`) e `seed`. A lista de características aceitas está em `GET /api/caracteristicas`.

### 9.4 Reproduzir dados, treino e avaliação
```bash
dvc repro            # recria RAW → PROCESSED → CURATED; treino e avaliação só rodam se algo mudar
dvc status           # "Data and pipelines are up to date" = dados idênticos aos registrados
dvc dag              # grafo do pipeline
python -m pokescolha.experiments      # refaz as 3 runs (~1 h em CPU com 2 núcleos)
python -m pokescolha.evaluate         # avaliação final + baselines
python -m pokescolha.analise_erros    # relatório de erros
pytest -q                             # testes automatizados
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://127.0.0.1:5000
```
Treinar uma versão maior com GPU: `notebooks/treino_colab.ipynb`.

## 10. Limitações e uso responsável
* **O modelo imita um especialista sintético.** A qualidade máxima é a das regras que geraram os dados. Ele não sabe nada de batalhas, fraquezas, estatísticas ou gerações além da 1ª.
* **Sem a regra de bloqueio**, a rede repete um Pokémon ou a linha evolutiva em 60,5% dos times. A regra é uma camada de engenharia, não conhecimento aprendido.
* O resumo às vezes repete uma característica ou cita tipos que não são os mais frequentes do time.
* Só aceita as 39 características da lista. Texto livre não é interpretado.
* **Não houve monitoramento em produção** (Prometheus/Grafana/drift). O plano seria medir latência, erros, a distribuição das características pedidas e a taxa de falhas da verificação automática por versão do modelo.
* **A imagem Docker não foi construída no ambiente de desenvolvimento**: o acesso ao Docker Hub estava bloqueado pela rede. O Dockerfile foi validado reproduzindo seus passos: as mesmas dependências, só os arquivos copiados pelo `COPY`, um usuário sem root e o mesmo comando `uvicorn`. O HEALTHCHECK e o `/predict` funcionaram. Confirme com `docker build` antes da apresentação.
* **Direitos:** Pokémon e os nomes das espécies são marcas de Nintendo, Game Freak e The Pokémon Company. São usados apenas para fins acadêmicos, sem imagens oficiais. O código e os dados sintéticos estão sob licença MIT.

## 11. Estrutura do repositório
```
pokescolha/
├── README.md · ENTREGA_IA.json · LICENSE
├── params.yaml · dvc.yaml · dvc.lock · mlflow.db
├── requirements.txt · requirements-api.txt · pyproject.toml · Dockerfile
├── src/pokescolha/
│   ├── dominio.py · gerador.py        # base de conhecimento + simulador da fonte
│   ├── data/ingest.py · prepare.py · curate.py   # RAW → PROCESSED → CURATED
│   ├── tokenizer.py · formato.py · dataset.py
│   ├── model.py                        # MiniGPT (atenção à mão)
│   ├── train.py · experiments.py       # treino + MLflow + seleção
│   ├── baselines.py · metrics.py · evaluate.py · analise_erros.py · figuras.py
│   ├── generation.py                   # inferência
│   └── api/main.py                     # FastAPI
├── web/index.html                      # interface
├── models/best.pt · initial.pt · tokenizer.json
├── reports/metrics/ · reports/figures/ · reports/analise_erros.md
├── tests/                              # pytest
├── notebooks/treino_colab.ipynb
└── docs/GUIA_DEFESA.md                 # perguntas da banca → evidências
```
