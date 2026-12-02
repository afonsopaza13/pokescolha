# Guia de defesa — onde está cada evidência

Use este mapa durante a apresentação: cada pergunta provável da banca aponta para o arquivo e a função que a respondem. Os números citados estão em `reports/metrics/` e no README.

## 1. Problema (Prof. Gabriel Alencar e Prof. Hendrick Maia)

| Pergunta | Resposta curta | Onde mostrar |
|---|---|---|
| Quem usa e para quê? | Fãs e jogadores iniciantes que querem um time de 6 Pokémon com a "cara" deles; a IA traduz nome + 2 a 6 características em time + motivos. | Interface (`web/index.html`), README §1 |
| Entrada e saída? | Entrada: nome + 2–6 características pré-definidas. Saída: 6 linhas `N. motivo: Pokémon (Tipos)` + resumo. | `src/pokescolha/formato.py` |
| Métrica de sucesso? | Métricas automáticas da tarefa (formato, Pokémon válidos, tipos corretos, sem repetição, motivo coerente, cobertura) + NLL/perplexidade. | `src/pokescolha/metrics.py`, `reports/metrics/avaliacao.json` |

## 2. Big Data e Engenharia de Dados (Prof. Gabriel Alencar)

| Pergunta | Resposta curta | Onde mostrar |
|---|---|---|
| De onde vieram os dados? | São sintéticos. Um simulador do "sistema-fonte" aplica as minhas regras sobre a Pokédex da 1ª geração. A rede nunca vê as regras, só os textos exportados. | `src/pokescolha/gerador.py`, `dominio.py` |
| Como foi a ingestão? Batch ou streaming? | **Batch**: 6 lotes diários em JSON Lines. A ingestão é idempotente: um lote já ingerido com o mesmo SHA-256 é ignorado, e um lote alterado faz a ingestão falhar (a camada RAW é imutável). | `src/pokescolha/data/ingest.py`, `data/raw/_ingestao.json` |
| 5 Vs? | Ver README §2 (volume, velocidade, variedade, veracidade, valor). | README |
| RAW → PROCESSED → CURATED? | RAW = como chegou; PROCESSED = padronizado, validado, sem duplicatas, inválidos em quarentena; CURATED = splits + texto de treino + tokenizador. | `data/prepare.py`, `data/curate.py`, `dvc dag` |
| Que problemas de qualidade encontrou? | Espaços, caixa alta, nome vazio, Pokémon inexistente ("Missingno") e reenvios duplicados. Contagens antes e depois em `qualidade.json`. | `reports/metrics/qualidade.json` |
| Como evitou data leakage? | Split por GRUPO de características: a mesma combinação nunca está em dois splits. Nomes reservados só no teste. Tokenizador ajustado só no treino. As checagens são `assert`s no código e testes no pytest. | `curate.py` (asserts), `tests/test_dados.py` |
| E se o volume crescer 100×? | Hoje são cerca de 30 mil registros (~31 MB) e o Pandas/Python puro basta. Com 100×, eu particionaria os lotes, usaria Parquet e PySpark na preparação, e Kafka se a chegada virasse contínua. **Não implementei Spark/Kafka**: não há justificativa técnica no volume atual. | README §2 |

## 3. Rede neural e treino (Prof. Hendrick Maia)

| Pergunta | Resposta curta | Onde mostrar |
|---|---|---|
| O que é um token aqui? | Tokenizador híbrido: palavras frequentes no treino viram 1 token (" Pikachu", " gosta"); o resto é soletrado por caractere. Nomes de pessoas sempre por caractere. | `src/pokescolha/tokenizer.py` |
| Qual a tarefa matemática? | Prever o próximo token: P(xₜ₊₁ \| x₁…xₜ). X e Y deslocados em 1 posição. | `dataset.py` (`Lotes.lote`) |
| Por que a loss só na resposta? | O prompt é dado pelo usuário; o modelo deve aprender a montar o time. Posições do prompt recebem alvo −100 (ignorado). | `dataset.py` |
| Arquitetura? Shapes? | Embedding de token + posição → 4 blocos (LN → atenção multi-cabeça → residual; LN → FFN → residual) → LN → linear. (B,T) → (B,T,d) → (B,T,\|V\|). | `src/pokescolha/model.py` |
| Onde está a atenção? | `Head.forward`: Q=XW_Q, K=XW_K, V=XW_V; scores = QKᵀ/√d_head; máscara `tril` com −∞; softmax; A·V. Implementada à mão, como na aula. | `model.py` (`Head`) |
| Por que a máscara causal? | Para a posição t não ver t+1, t+2… O teste `test_mascara_causal_nao_ve_o_futuro` prova isso: alterar tokens futuros não altera os logits do passado. | `tests/test_model.py` |
| Por que GELU / não linearidade? | Sem ativação, empilhar camadas lineares continua sendo uma única transformação linear (aula "Por que uma rede precisa de não linearidade"). | `model.py` (`FeedForward`) |
| Quantos parâmetros? | Ver `/api/info` ou `n_parametros()`. Todos começam aleatórios (`_init`, normal com σ=0,02). | `model.py` |
| Prova de que os pesos começam aleatórios? | Loss inicial ≈ ln\|V\| = ln 420 ≈ 6,04, o valor de um chute uniforme. O teste `test_loss_inicial_proxima_de_ln_V` confere isso. | log de treino, `tests/test_model.py` |
| Onde estão forward, loss, backward e step? | `train.py`, laço principal, comentários 1 a 5. | `src/pokescolha/train.py` |
| Otimizador e LR? | AdamW, aquecimento linear de 100 passos + decaimento cosseno, clipping da norma do gradiente em 1,0. | `train.py` (`lr_no_passo`) |
| Overfitting? | Ver curvas treino × validação em `reports/figures/`. | `reports/figures/curvas_*.png` |
| Baseline? | Bigrama (n-gram), aleatório válido e popularidade condicionada, avaliados com as mesmas métricas. | `baselines.py`, `avaliacao.json` |

## 4. MLOps (Prof. Gabriel Alencar)

| Pergunta | Resposta curta | Onde mostrar |
|---|---|---|
| Git × DVC? | O Git versiona código, `params.yaml`, `dvc.yaml` e `dvc.lock`. O DVC registra o hash dos dados (RAW/PROCESSED/CURATED) e do modelo; os dados ficam fora do Git e são reproduzidos com `dvc repro`. | `dvc.lock`, `git log` |
| O que o MLflow registrou? | 3 runs (só a LR muda): parâmetros, loss de treino e validação por passo, norma do gradiente, curva, hash do commit e do dataset. | `mlflow ui --backend-store-uri sqlite:///mlflow.db` |
| Como ligar o modelo à run? | `models/best.pt` guarda `run_name`; `experimentos.json` e a tag `best_checkpoint_sha256` no MLflow guardam o hash. | `reports/metrics/experimentos.json` |
| Testes? | `pytest -q`: dados, tokenizador, máscara causal, gradientes, métricas, recarga do checkpoint e contrato da API. | `tests/` |
| A API usa os pesos reais? | Sim. `/predict` chama `PokEscolha.montar_equipe`, que gera token a token com `models/best.pt`. Mesma semente, mesma resposta; semente diferente, time diferente. | `api/main.py`, `/docs` |
| Docker? | Imagem `python:3.12-slim`, PyTorch CPU, usuário sem root, HEALTHCHECK em `/health`. | `Dockerfile` |
| O que é rede e o que é regra? | Rede: todo o texto. Regras opcionais: temperatura/top-k e bloqueio de linha evolutiva repetida. A verificação só confere, nunca corrige. As métricas são reportadas com e sem o bloqueio. | `generation.py`, `avaliacao.json` |
| Monitoramento? | Não implementado. Plano: medir latência e erros em `/metrics` (Prometheus), e o drift da distribuição das características pedidas. | README §Limitações |

## 5. Frase de abertura (adapte)

> "O PokEscolha monta um time de 6 Pokémon para uma pessoa a partir do nome e de 2 a 6 características. Gerei cerca de 30 mil exemplos sintéticos em 6 lotes, tratei os dados em três camadas e separei treino, validação e teste por combinação de características, para medir generalização. Treinei do zero um Transformer causal com atenção implementada à mão, comparei 3 learning rates no MLflow e com baselines, e disponibilizei a inferência numa API com interface e Docker. Agora vou mostrar as evidências."
