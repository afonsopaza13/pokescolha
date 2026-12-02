# Análise de erros no teste reservado

Gerado por `python -m pokescolha.analise_erros` a partir de 200 pedidos do teste (combinações de características nunca vistas no treino). Mesma semente e decodificação (temperatura 0,7, top-k 10) para todos os sistemas.

## 1. Quanto a rede se aproxima do especialista que gerou os dados?

| Métrica | Referência (especialista) | MiniGPT + bloqueio | MiniGPT só rede |
|---|---:|---:|---:|
| formato | 100.0% | 100.0% | 100.0% |
| nomes_validos | 100.0% | 100.0% | 100.0% |
| tipos_corretos | 100.0% | 100.0% | 100.0% |
| sem_repeticao | 100.0% | 100.0% | 39.5% |
| motivo_coerente | 100.0% | 99.8% | 99.6% |
| nome_copiado | 100.0% | 100.0% | 100.0% |
| cobertura | 100.0% | 98.5% | 98.1% |
| resumo | 100.0% | 100.0% | 100.0% |
| diversidade_pokedex | 100.0% | 99.3% | 97.3% |
| resumo cita os 2 tipos mais frequentes | 100.0% | 82.0% | 76.0% |

O especialista atinge 100% em todas as métricas por construção (os dados vêm dele). A diferença entre a referência e o MiniGPT é o que a rede ainda não aprendeu.

## 2. Erro principal: repetição de linha evolutiva (só a rede)

Sem a regra de bloqueio, 121 de 200 times repetem um Pokémon ou a linha evolutiva. Categorias: pokemon_repetido = 97, mesma_linha_evolutiva = 24, caracteristica_pedida_nao_citada = 17, resumo_com_tipos_errados = 48, mais_de_2_do_mesmo_tipo_principal = 70, motivo_cita_caracteristica_nao_pedida = 4, resumo_repete_caracteristica = 42.

Posição em que a primeira repetição aparece: 2ª linha = 2, 3ª linha = 15, 4ª linha = 36, 5ª linha = 33, 6ª linha = 35. As repetições se concentram no fim do time: quanto mais escolhas a rede precisa "lembrar", mais ela falha. Essa é uma restrição de longo alcance que um modelo de 4 blocos, treinado por 2.000 passos, ainda não aprendeu por completo. Os dados de treino NUNCA repetem a linha, então isso é uma limitação de aprendizado, não um defeito dos dados.

**Decisão de engenharia:** na aplicação, a regra `bloquear_repeticao` zera a probabilidade dos tokens de Pokémon de linhas já usadas. Ela é declarada na resposta da API e na interface e pode ser desligada. As métricas são publicadas com e sem a regra.

**Pedido:** Parabru — calmo, misterioso  
**Erros:** pokemon_repetido

```text
1. Pela calma de Parabru: Wartortle (Água)
2. Pelo jeito misterioso de Parabru: Haunter (Fantasma/Venenoso)
3. Pelo jeito misterioso: Haunter (Fantasma/Venenoso)
4. Refletindo a calma: Exeggutor (Planta/Psíquico)
5. Para representar o jeito misterioso de Parabru: Mew (Psíquico)
6. Para equilibrar os tipos: Pidgey (Normal/Voador)
Resumo: A equipe de Parabru tem base Psíquico e Venenoso, unindo a calma e o jeito misterioso.
```

**Pedido:** Benício — alegre, gosta de montanhas, leal, inteligente  
**Erros:** pokemon_repetido

```text
1. Pela alegria: Poliwag (Água)
2. Pelo gosto por montanhas: Nidoqueen (Venenoso/Terrestre)
3. Refletindo a lealdade: Arcanine (Fogo)
4. Refletindo a inteligência: Mr. Mime (Psíquico/Fada)
5. Para representar a alegria de Benício: Pikachu (Elétrico)
6. Combinando com a alegria de Benício: Pikachu (Elétrico)
Resumo: Benício ganha uma equipe centrada em Água e Terrestre, pensada para a alegria e o gosto por montanhas.
```

**Pedido:** Toli — misterioso, sonhador, competitivo, gosta do calor  
**Erros:** mesma_linha_evolutiva, caracteristica_pedida_nao_citada

```text
1. Pelo jeito sonhador: Mew (Psíquico)
2. Pelo jeito sonhador de Toli: Clefairy (Fada)
3. Pelo espírito competitivo de Toli: Machamp (Lutador)
4. Pelo gosto pelo calor: Charmander (Fogo)
5. Pelo espírito competitivo de Toli: Machoke (Lutador)
6. Para representar o espírito competitivo de Toli: Poliwrath (Água/Lutador)
Resumo: Um time com foco em Lutador e Psíquico para traduzir o espírito competitivo e o jeito sonhador de Toli.
```

## 3. Erros que restam com o bloqueio

Categorias (em 200 times): resumo_repete_caracteristica = 57, mais_de_2_do_mesmo_tipo_principal = 36, resumo_com_tipos_errados = 36, caracteristica_pedida_nao_citada = 15, motivo_cita_caracteristica_nao_pedida = 2. Nas respostas de referência do especialista para os mesmos pedidos: 0 ocorrências.

- **característica pedida não citada**: a rede usa uma mesma característica em vários Pokémon e esquece outra, sobretudo com 5–6 características. O especialista sempre cita todas, então é um erro real da rede.

- **motivo com característica não pedida**: troca de frases parecidas (ex.: "gosto pelo frio" → "gosto pelo calor") ou uma característica comum no treino que não estava no pedido (ex.: "carinho").

- **mais de 2 do mesmo tipo principal**: o especialista limita cada tipo principal a 2 Pokémon; a rede aprendeu essa preferência só em parte (ex.: Kadabra, Mew e Mewtwo, todos Psíquico).

- **resumo repete característica**: "pensada para a inteligência e a inteligência" — a rede copia a estrutura do resumo, mas às vezes escolhe a mesma característica duas vezes.

- **resumo com tipos errados**: o resumo é escrito depois das 6 linhas e precisa "contar" os tipos do time. A rede acerta o estilo, mas às vezes não a contagem.

### Exemplos reais (com bloqueio)

**Pedido:** Toli — misterioso, sonhador, competitivo, gosta do calor  
**Erros:** caracteristica_pedida_nao_citada

```text
1. Pelo jeito sonhador: Mew (Psíquico)
2. Pelo jeito sonhador de Toli: Clefairy (Fada)
3. Pelo espírito competitivo de Toli: Machamp (Lutador)
4. Pelo gosto pelo calor: Charmander (Fogo)
5. Pelo espírito competitivo de Toli: Tauros (Normal)
6. Para representar o espírito competitivo de Toli: Nidoking (Venenoso/Terrestre)
Resumo: Um time com foco em Psíquico e Fada para traduzir o espírito competitivo e o jeito sonhador de Toli.
```

**Pedido:** Rômulo — gosta de viajar, gosta de estudar, preguiçoso, gosta do frio  
**Erros:** resumo_repete_caracteristica

```text
1. Pela vontade de viajar de Rômulo: Pidgey (Normal/Voador)
2. Pela dedicação aos estudos: Alakazam (Psíquico)
3. Pela preguiça de Rômulo: Snorlax (Normal)
4. Pelo gosto pelo frio: Shellder (Água)
5. Pelo gosto pelo frio: Jynx (Gelo/Psíquico)
6. Pela dedicação aos estudos de Rômulo: Mew (Psíquico)
Resumo: Um time com foco em Psíquico e Normal para traduzir a dedicação aos estudos e a dedicação aos estudos de Rômulo.
```

**Pedido:** Cato — gosta de estudar, aventureira  
**Erros:** mais_de_2_do_mesmo_tipo_principal

```text
1. Pela dedicação aos estudos de Cato: Abra (Psíquico)
2. Pelo espírito aventureiro: Pidgeot (Normal/Voador)
3. Pelo espírito aventureiro: Aerodactyl (Pedra/Voador)
4. Refletindo o espírito aventureiro: Fearow (Normal/Voador)
5. Combinando com o espírito aventureiro de Cato: Charizard (Fogo/Voador)
6. Para representar o espírito aventureiro de Cato: Doduo (Normal/Voador)
Resumo: Cato ganha uma equipe centrada em Voador e Normal, pensada para o espírito aventureiro e a dedicação aos estudos.
```

**Pedido:** Aline — competitiva, gosta de viajar, forte, inteligente, gosta de esportes, gosta de tecnologia  
**Erros:** caracteristica_pedida_nao_citada

```text
1. Pelo espírito competitivo: Machoke (Lutador)
2. Pela vontade de viajar de Aline: Pidgey (Normal/Voador)
3. Pela força de Aline: Blastoise (Água)
4. Pela inteligência: Kadabra (Psíquico)
5. Refletindo a paixão por esportes: Rapidash (Fogo)
6. Refletindo a paixão por esportes: Poliwrath (Água/Lutador)
Resumo: Um time com foco em Lutador e Água para traduzir o espírito competitivo e a vontade de viajar de Aline.
```

**Pedido:** Joflata — misteriosa, gosta de terror, gosta de montanhas, explosiva  
**Erros:** caracteristica_pedida_nao_citada, resumo_com_tipos_errados, mais_de_2_do_mesmo_tipo_principal, resumo_repete_caracteristica

```text
1. Pelo jeito misterioso de Joflata: Gengar (Fantasma/Venenoso)
2. Pelo gosto por terror: Ekans (Venenoso)
3. Refletindo o gosto por terror: Weezing (Venenoso)
4. Pelo temperamento explosivo: Magmar (Fogo)
5. Pelo temperamento explosivo: Nidorino (Venenoso)
6. Pelo temperamento explosivo de Joflata: Flareon (Fogo)
Resumo: A equipe de Joflata tem base Venenoso e Fantasma, unindo o gosto por terror e o gosto por terror.
```

**Pedido:** Bitonxa — competitiva, gosta de ciência, corajosa, calma  
**Erros:** resumo_com_tipos_errados

```text
1. Combinando com o espírito competitivo de Bitonxa: Hitmonchan (Lutador)
2. Refletindo a curiosidade científica: Weezing (Venenoso)
3. Pela coragem de Bitonxa: Dragonite (Dragão/Voador)
4. Refletindo a calma: Ivysaur (Planta/Venenoso)
5. Para representar o espírito competitivo de Bitonxa: Dodrio (Normal/Voador)
6. Para trazer um tipo que faltava: Ekans (Venenoso)
Resumo: Bitonxa ganha uma equipe centrada em Venenoso e Planta, pensada para o espírito competitivo e a curiosidade científica.
```

**Pedido:** Noclali — forte, engraçada, corajosa, séria  
**Erros:** resumo_repete_caracteristica

```text
1. Refletindo a força: Primeape (Lutador)
2. Pelo bom humor: Haunter (Fantasma/Venenoso)
3. Refletindo a coragem: Arcanine (Fogo)
4. Pela seriedade: Kabutops (Pedra/Água)
5. Refletindo a força: Hitmonlee (Lutador)
6. Para representar a força de Noclali: Poliwrath (Água/Lutador)
Resumo: Um time com foco em Lutador e Água para traduzir a força e a força de Nocli.
```

**Pedido:** Wilrapa — preguiçosa, séria, criativa, gosta de história, tímida, gosta de montanhas  
**Erros:** resumo_repete_caracteristica

```text
1. Pela preguiça: Snorlax (Normal)
2. Pela seriedade: Magnemite (Elétrico/Aço)
3. Refletindo a criatividade: Jynx (Gelo/Psíquico)
4. Combinando com o interesse por história de Wilrapa: Kabuto (Pedra/Água)
5. Combinando com a timidez de Wilrapa: Oddish (Planta/Venenoso)
6. Combinando com o gosto por montanhas de Wilrapa: Marowak (Terrestre)
Resumo: Um time com foco em Normal e Elétrico para traduzir a preguiça e a preguiça de Wilrapa.
```

**Pedido:** Racla — elegante, forte  
**Erros:** mais_de_2_do_mesmo_tipo_principal, resumo_repete_caracteristica

```text
1. Pela elegância de Racla: Seaking (Água)
2. Para representar a força de Racla: Primeape (Lutador)
3. Combinando com a força de Racla: Machop (Lutador)
4. Pela força: Hitmonlee (Lutador)
5. Refletindo a força: Marowak (Terrestre)
6. Combinando com a força de Racla: Hitmonchan (Lutador)
Resumo: Um time com foco em Lutador e Água para traduzir a força e a força de Racla.
```

**Pedido:** Flávia — aventureira, gosta de comer, gosta de história, leal  
**Erros:** resumo_com_tipos_errados

```text
1. Pelo espírito aventureiro: Pidgeot (Normal/Voador)
2. Para representar o amor pela comida de Flávia: Parasect (Inseto/Planta)
3. Pelo interesse por história de Flávia: Kabuto (Pedra/Água)
4. Pela lealdade: Arcanine (Fogo)
5. Pelo espírito aventureiro de Flávia: Aerodactyl (Pedra/Voador)
6. Pelo espírito aventureiro de Flávia: Scyther (Inseto/Voador)
Resumo: Flávia ganha uma equipe centrada em Voador e Normal, pensada para o espírito aventureiro e o amor pela comida.
```

**Pedido:** Yulilé — gosta de viajar, gosta de natureza, corajosa  
**Erros:** resumo_com_tipos_errados

```text
1. Pela vontade de viajar: Farfetch'd (Normal/Voador)
2. Pelo amor pela natureza: Venonat (Inseto/Venenoso)
3. Pela coragem de Yulilé: Dratini (Dragão)
4. Para representar a coragem de Yulilé: Primeape (Lutador)
5. Combinando com a coragem de Yulilé: Machoke (Lutador)
6. Para equilibrar os tipos: Paras (Inseto/Planta)
Resumo: Yulilé ganha uma equipe centrada em Normal e Voador, pensada para a coragem e o amor pela natureza.
```

**Pedido:** Quirino — calmo, agitado, sério  
**Erros:** resumo_com_tipos_errados, mais_de_2_do_mesmo_tipo_principal

```text
1. Pela calma: Staryu (Água)
2. Pela energia: Raichu (Elétrico)
3. Pela seriedade: Magnemite (Elétrico/Aço)
4. Pela energia: Jolteon (Elétrico)
5. Pela calma de Quirino: Exeggutor (Planta/Psíquico)
6. Pela energia de Quirino: Zapdos (Elétrico/Voador)
Resumo: Quirino ganha uma equipe centrada em Elétrico e Elétrico, pensada para a calma e a energia.
```

## 4. O que eu faria com mais tempo

1. Treinar por mais passos ou com um modelo maior (notebook do Colab) e medir se a repetição sem bloqueio cai.
2. Gerar mais exemplos com 5 e 6 características, onde a cobertura é menor.
3. Adicionar ao treino uma penalidade ou exemplos negativos para repetição (hoje a rede só vê exemplos corretos).
