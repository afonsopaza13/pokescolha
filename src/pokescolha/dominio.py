"""Base de conhecimento do domínio PokEscolha.

Fonte: Pokédex da 1ª geração (151 espécies) com tipos, linha evolutiva e
estágio final, mais tabelas de tags e características definidas pelo autor
(Afonso da Paz Brito Júnior) em MiniGPT_Pokemon_10.py. Esses dados alimentam
o SIMULADOR da fonte (gerador.py); a rede neural nunca lê este módulo durante
o treino, apenas os textos gerados a partir dele.
"""

POKEDEX_TXT = """
1;Bulbasaur;Planta;Venenoso;1;N
2;Ivysaur;Planta;Venenoso;1;N
3;Venusaur;Planta;Venenoso;1;S
4;Charmander;Fogo;;2;N
5;Charmeleon;Fogo;;2;N
6;Charizard;Fogo;Voador;2;S
7;Squirtle;Água;;3;N
8;Wartortle;Água;;3;N
9;Blastoise;Água;;3;S
10;Caterpie;Inseto;;4;N
11;Metapod;Inseto;;4;N
12;Butterfree;Inseto;Voador;4;S
13;Weedle;Inseto;Venenoso;5;N
14;Kakuna;Inseto;Venenoso;5;N
15;Beedrill;Inseto;Venenoso;5;S
16;Pidgey;Normal;Voador;6;N
17;Pidgeotto;Normal;Voador;6;N
18;Pidgeot;Normal;Voador;6;S
19;Rattata;Normal;;7;N
20;Raticate;Normal;;7;S
21;Spearow;Normal;Voador;8;N
22;Fearow;Normal;Voador;8;S
23;Ekans;Venenoso;;9;N
24;Arbok;Venenoso;;9;S
25;Pikachu;Elétrico;;10;N
26;Raichu;Elétrico;;10;S
27;Sandshrew;Terrestre;;11;N
28;Sandslash;Terrestre;;11;S
29;Nidoran♀;Venenoso;;12;N
30;Nidorina;Venenoso;;12;N
31;Nidoqueen;Venenoso;Terrestre;12;S
32;Nidoran♂;Venenoso;;13;N
33;Nidorino;Venenoso;;13;N
34;Nidoking;Venenoso;Terrestre;13;S
35;Clefairy;Fada;;14;N
36;Clefable;Fada;;14;S
37;Vulpix;Fogo;;15;N
38;Ninetales;Fogo;;15;S
39;Jigglypuff;Normal;Fada;16;N
40;Wigglytuff;Normal;Fada;16;S
41;Zubat;Venenoso;Voador;17;N
42;Golbat;Venenoso;Voador;17;S
43;Oddish;Planta;Venenoso;18;N
44;Gloom;Planta;Venenoso;18;N
45;Vileplume;Planta;Venenoso;18;S
46;Paras;Inseto;Planta;19;N
47;Parasect;Inseto;Planta;19;S
48;Venonat;Inseto;Venenoso;20;N
49;Venomoth;Inseto;Venenoso;20;S
50;Diglett;Terrestre;;21;N
51;Dugtrio;Terrestre;;21;S
52;Meowth;Normal;;22;N
53;Persian;Normal;;22;S
54;Psyduck;Água;;23;N
55;Golduck;Água;;23;S
56;Mankey;Lutador;;24;N
57;Primeape;Lutador;;24;S
58;Growlithe;Fogo;;25;N
59;Arcanine;Fogo;;25;S
60;Poliwag;Água;;26;N
61;Poliwhirl;Água;;26;N
62;Poliwrath;Água;Lutador;26;S
63;Abra;Psíquico;;27;N
64;Kadabra;Psíquico;;27;N
65;Alakazam;Psíquico;;27;S
66;Machop;Lutador;;28;N
67;Machoke;Lutador;;28;N
68;Machamp;Lutador;;28;S
69;Bellsprout;Planta;Venenoso;29;N
70;Weepinbell;Planta;Venenoso;29;N
71;Victreebel;Planta;Venenoso;29;S
72;Tentacool;Água;Venenoso;30;N
73;Tentacruel;Água;Venenoso;30;S
74;Geodude;Pedra;Terrestre;31;N
75;Graveler;Pedra;Terrestre;31;N
76;Golem;Pedra;Terrestre;31;S
77;Ponyta;Fogo;;32;N
78;Rapidash;Fogo;;32;S
79;Slowpoke;Água;Psíquico;33;N
80;Slowbro;Água;Psíquico;33;S
81;Magnemite;Elétrico;Aço;34;N
82;Magneton;Elétrico;Aço;34;S
83;Farfetch'd;Normal;Voador;35;S
84;Doduo;Normal;Voador;36;N
85;Dodrio;Normal;Voador;36;S
86;Seel;Água;;37;N
87;Dewgong;Água;Gelo;37;S
88;Grimer;Venenoso;;38;N
89;Muk;Venenoso;;38;S
90;Shellder;Água;;39;N
91;Cloyster;Água;Gelo;39;S
92;Gastly;Fantasma;Venenoso;40;N
93;Haunter;Fantasma;Venenoso;40;N
94;Gengar;Fantasma;Venenoso;40;S
95;Onix;Pedra;Terrestre;41;S
96;Drowzee;Psíquico;;42;N
97;Hypno;Psíquico;;42;S
98;Krabby;Água;;43;N
99;Kingler;Água;;43;S
100;Voltorb;Elétrico;;44;N
101;Electrode;Elétrico;;44;S
102;Exeggcute;Planta;Psíquico;45;N
103;Exeggutor;Planta;Psíquico;45;S
104;Cubone;Terrestre;;46;N
105;Marowak;Terrestre;;46;S
106;Hitmonlee;Lutador;;47;S
107;Hitmonchan;Lutador;;48;S
108;Lickitung;Normal;;49;S
109;Koffing;Venenoso;;50;N
110;Weezing;Venenoso;;50;S
111;Rhyhorn;Terrestre;Pedra;51;N
112;Rhydon;Terrestre;Pedra;51;S
113;Chansey;Normal;;52;S
114;Tangela;Planta;;53;S
115;Kangaskhan;Normal;;54;S
116;Horsea;Água;;55;N
117;Seadra;Água;;55;S
118;Goldeen;Água;;56;N
119;Seaking;Água;;56;S
120;Staryu;Água;;57;N
121;Starmie;Água;Psíquico;57;S
122;Mr. Mime;Psíquico;Fada;58;S
123;Scyther;Inseto;Voador;59;S
124;Jynx;Gelo;Psíquico;60;S
125;Electabuzz;Elétrico;;61;S
126;Magmar;Fogo;;62;S
127;Pinsir;Inseto;;63;S
128;Tauros;Normal;;64;S
129;Magikarp;Água;;65;N
130;Gyarados;Água;Voador;65;S
131;Lapras;Água;Gelo;66;S
132;Ditto;Normal;;67;S
133;Eevee;Normal;;68;N
134;Vaporeon;Água;;68;S
135;Jolteon;Elétrico;;68;S
136;Flareon;Fogo;;68;S
137;Porygon;Normal;;69;S
138;Omanyte;Pedra;Água;70;N
139;Omastar;Pedra;Água;70;S
140;Kabuto;Pedra;Água;71;N
141;Kabutops;Pedra;Água;71;S
142;Aerodactyl;Pedra;Voador;72;S
143;Snorlax;Normal;;73;S
144;Articuno;Gelo;Voador;74;S
145;Zapdos;Elétrico;Voador;75;S
146;Moltres;Fogo;Voador;76;S
147;Dratini;Dragão;;77;N
148;Dragonair;Dragão;;77;N
149;Dragonite;Dragão;Voador;77;S
150;Mewtwo;Psíquico;;78;S
151;Mew;Psíquico;;79;S
"""

LENDARIOS = {"Articuno", "Zapdos", "Moltres", "Mewtwo", "Mew"}

POKEDEX = []
for linha in POKEDEX_TXT.strip().splitlines():
    num, nome, t1, t2, linha_evo, final = linha.split(";")
    tipos = [t1] + ([t2] if t2 else [])
    POKEDEX.append({
        "num": int(num),
        "nome": nome,
        "tipos": tipos,
        "linha": int(linha_evo),
        "final": final == "S",
        "lendario": nome in LENDARIOS,
        "tags": set(),
    })

POR_NOME = {p["nome"]: p for p in POKEDEX}


TAGS = {
    "forte": ["Machamp", "Machoke", "Golem", "Rhydon", "Onix", "Snorlax", "Gyarados",
              "Dragonite", "Nidoking", "Nidoqueen", "Kangaskhan", "Tauros", "Poliwrath",
              "Hitmonchan", "Hitmonlee", "Blastoise", "Kingler", "Pinsir", "Arcanine",
              "Charizard", "Venusaur", "Marowak", "Graveler", "Primeape", "Mewtwo"],
    "rapido": ["Jolteon", "Electrode", "Rapidash", "Ponyta", "Aerodactyl", "Dugtrio",
               "Scyther", "Fearow", "Dodrio", "Pidgeot", "Persian", "Raichu", "Arcanine",
               "Starmie", "Alakazam", "Zapdos", "Raticate", "Tauros", "Kabutops", "Golduck"],
    "inteligente": ["Alakazam", "Kadabra", "Abra", "Mewtwo", "Mew", "Porygon", "Starmie",
                    "Hypno", "Exeggutor", "Mr. Mime", "Golduck", "Meowth", "Slowbro",
                    "Magneton", "Omastar", "Lapras"],
    "fofo": ["Pikachu", "Eevee", "Clefairy", "Jigglypuff", "Vulpix", "Psyduck", "Squirtle",
             "Bulbasaur", "Charmander", "Oddish", "Snorlax", "Chansey", "Growlithe",
             "Slowpoke", "Dratini", "Ponyta", "Meowth", "Seel", "Poliwag", "Mew",
             "Clefable", "Wigglytuff", "Cubone", "Ditto", "Diglett", "Caterpie",
             "Horsea", "Vaporeon"],
    "misterioso": ["Gengar", "Haunter", "Gastly", "Mew", "Mewtwo", "Hypno", "Drowzee",
                   "Jynx", "Ditto", "Porygon", "Clefable", "Ninetales", "Articuno",
                   "Zapdos", "Moltres", "Alakazam", "Starmie", "Lapras", "Golbat"],
    "elegante": ["Ninetales", "Rapidash", "Vaporeon", "Dragonair", "Lapras", "Articuno",
                 "Butterfree", "Persian", "Starmie", "Seaking", "Dewgong", "Moltres",
                 "Arcanine", "Venomoth", "Jynx", "Alakazam"],
    "protetor": ["Arcanine", "Growlithe", "Kangaskhan", "Chansey", "Blastoise", "Lapras",
                 "Dragonite", "Marowak", "Cubone", "Wigglytuff", "Clefable", "Golem",
                 "Onix", "Cloyster", "Machamp", "Snorlax", "Nidoqueen"],
    "calmo": ["Slowpoke", "Slowbro", "Snorlax", "Lapras", "Vaporeon", "Venusaur",
              "Exeggutor", "Tangela", "Lickitung", "Chansey", "Dewgong", "Omastar",
              "Dragonair", "Seel", "Wartortle", "Ivysaur"],
    "agressivo": ["Primeape", "Mankey", "Gyarados", "Tauros", "Electrode", "Voltorb",
                  "Beedrill", "Fearow", "Arbok", "Nidoking", "Rhydon", "Golem", "Magmar",
                  "Scyther", "Pinsir", "Raticate", "Spearow", "Kingler", "Nidorino"],
    "brincalhao": ["Gengar", "Haunter", "Pikachu", "Mr. Mime", "Jigglypuff", "Clefairy",
                   "Meowth", "Ditto", "Diglett", "Dugtrio", "Poliwag", "Mankey", "Voltorb",
                   "Psyduck", "Jynx", "Eevee", "Seel", "Lickitung", "Raichu"],
    "raro": ["Articuno", "Zapdos", "Moltres", "Mewtwo", "Mew", "Dragonite", "Lapras",
             "Aerodactyl", "Snorlax", "Chansey", "Kangaskhan", "Tauros", "Scyther",
             "Pinsir", "Porygon", "Ditto", "Dragonair"],
    "antigo": ["Omanyte", "Omastar", "Kabuto", "Kabutops", "Aerodactyl", "Onix",
               "Rhyhorn", "Rhydon", "Cubone", "Marowak", "Geodude", "Golem", "Mew"],
    "assustador": ["Gengar", "Haunter", "Gastly", "Arbok", "Ekans", "Golbat", "Zubat",
                   "Muk", "Grimer", "Weezing", "Koffing", "Hypno", "Drowzee", "Marowak",
                   "Cubone", "Parasect", "Tentacruel", "Beedrill", "Gyarados", "Mewtwo"],
    "dorminhoco": ["Snorlax", "Slowpoke", "Slowbro", "Drowzee", "Hypno", "Jigglypuff",
                   "Psyduck", "Metapod", "Kakuna", "Lickitung", "Wigglytuff"],
    "guloso": ["Snorlax", "Lickitung", "Muk", "Grimer", "Slowpoke", "Victreebel",
               "Weepinbell", "Bellsprout", "Parasect", "Krabby", "Kingler", "Gloom"],
    "artistico": ["Jigglypuff", "Wigglytuff", "Lapras", "Mr. Mime", "Jynx", "Butterfree",
                  "Ninetales", "Clefable", "Clefairy", "Venomoth", "Vileplume"],
    "esportivo": ["Machamp", "Machoke", "Machop", "Hitmonlee", "Hitmonchan", "Primeape",
                  "Mankey", "Poliwrath", "Electabuzz", "Kangaskhan", "Tauros", "Golduck",
                  "Nidoking", "Scyther", "Dodrio", "Rapidash"],
    "teimoso": ["Tauros", "Onix", "Rhyhorn", "Rhydon", "Slowbro", "Primeape", "Golem",
                "Graveler", "Sandslash", "Kingler", "Cloyster", "Muk"],
}

for tag, nomes in TAGS.items():
    for nome in nomes:
        if nome in POR_NOME:
            POR_NOME[nome]["tags"].add(tag)


CARACTERISTICAS = {
    "corajoso":    dict(m="corajoso", f="corajosa", nome="a coragem",
                        tipos=["Fogo", "Dragão", "Lutador"], tags=["forte"]),
    "calmo":       dict(m="calmo", f="calma", nome="a calma",
                        tipos=["Água", "Planta"], tags=["calmo"]),
    "competitivo": dict(m="competitivo", f="competitiva", nome="o espírito competitivo",
                        tipos=["Lutador", "Dragão"], tags=["forte", "rapido", "esportivo"]),
    "timido":      dict(m="tímido", f="tímida", nome="a timidez",
                        tipos=["Inseto"], tags=["fofo"],
                        extras=["Abra", "Ditto", "Diglett", "Shellder", "Oddish", "Cubone"]),
    "alegre":      dict(m="alegre", f="alegre", nome="a alegria",
                        tipos=["Fada", "Elétrico"], tags=["fofo", "brincalhao"]),
    "leal":        dict(m="leal", f="leal", nome="a lealdade",
                        tipos=[], tags=["protetor"],
                        extras=["Growlithe", "Arcanine", "Pikachu", "Eevee"]),
    "inteligente": dict(m="inteligente", f="inteligente", nome="a inteligência",
                        tipos=["Psíquico"], tags=["inteligente"]),
    "engracado":   dict(m="engraçado", f="engraçada", nome="o bom humor",
                        tipos=[], tags=["brincalhao"]),
    "protetor":    dict(m="protetor", f="protetora", nome="o instinto protetor",
                        tipos=["Pedra", "Aço"], tags=["protetor"]),
    "agitado":     dict(m="agitado", f="agitada", nome="a energia",
                        tipos=["Elétrico"], tags=["rapido", "brincalhao"]),
    "misterioso":  dict(m="misterioso", f="misteriosa", nome="o jeito misterioso",
                        tipos=["Fantasma", "Psíquico"], tags=["misterioso"]),
    "elegante":    dict(m="elegante", f="elegante", nome="a elegância",
                        tipos=["Fada", "Gelo"], tags=["elegante"]),
    "teimoso":     dict(m="teimoso", f="teimosa", nome="a teimosia",
                        tipos=["Pedra", "Terrestre"], tags=["teimoso"]),
    "preguicoso":  dict(m="preguiçoso", f="preguiçosa", nome="a preguiça",
                        tipos=[], tags=["dorminhoco", "calmo"]),
    "carinhoso":   dict(m="carinhoso", f="carinhosa", nome="o carinho",
                        tipos=["Fada"], tags=["fofo"], extras=["Chansey", "Lapras"]),
    "explosivo":   dict(m="explosivo", f="explosiva", nome="o temperamento explosivo",
                        tipos=["Fogo"], tags=["agressivo"]),
    "criativo":    dict(m="criativo", f="criativa", nome="a criatividade",
                        tipos=["Psíquico"], tags=["artistico"], extras=["Ditto", "Porygon"]),
    "aventureiro": dict(m="aventureiro", f="aventureira", nome="o espírito aventureiro",
                        tipos=["Voador"], tags=["rapido"],
                        extras=["Charizard", "Lapras", "Aerodactyl", "Pidgeot", "Dragonite"]),
    "sonhador":    dict(m="sonhador", f="sonhadora", nome="o jeito sonhador",
                        tipos=["Fada"], tags=[],
                        extras=["Drowzee", "Hypno", "Mew", "Jigglypuff", "Butterfree",
                                "Clefairy", "Clefable", "Starmie"]),
    "forte":       dict(m="forte", f="forte", nome="a força",
                        tipos=["Lutador"], tags=["forte"]),
    "rapido":      dict(m="rápido", f="rápida", nome="a rapidez",
                        tipos=[], tags=["rapido"]),
    "serio":       dict(m="sério", f="séria", nome="a seriedade",
                        tipos=["Aço"], tags=["teimoso"],
                        extras=["Alakazam", "Machamp", "Kabutops", "Hitmonchan", "Golem"]),

    "mar":         dict(m="ama o mar", f="ama o mar", nome="o amor pelo mar",
                        tipos=["Água"], tags=[]),
    "natureza":    dict(m="gosta de natureza", f="gosta de natureza", nome="o amor pela natureza",
                        tipos=["Planta", "Inseto"], tags=[]),
    "montanhas":   dict(m="gosta de montanhas", f="gosta de montanhas", nome="o gosto por montanhas",
                        tipos=["Pedra", "Terrestre"], tags=[]),
    "frio":        dict(m="gosta do frio", f="gosta do frio", nome="o gosto pelo frio",
                        tipos=["Gelo"], tags=[], extras=["Seel", "Shellder"]),
    "calor":       dict(m="gosta do calor", f="gosta do calor", nome="o gosto pelo calor",
                        tipos=["Fogo"], tags=[]),
    "tecnologia":  dict(m="gosta de tecnologia", f="gosta de tecnologia", nome="a paixão por tecnologia",
                        tipos=["Elétrico", "Aço"], tags=[], extras=["Porygon"]),
    "viajar":      dict(m="gosta de viajar", f="gosta de viajar", nome="a vontade de viajar",
                        tipos=["Voador"], tags=[], extras=["Lapras"]),
    "terror":      dict(m="gosta de terror", f="gosta de terror", nome="o gosto por terror",
                        tipos=["Fantasma"], tags=["assustador"]),
    "estudar":     dict(m="gosta de estudar", f="gosta de estudar", nome="a dedicação aos estudos",
                        tipos=["Psíquico"], tags=["inteligente"]),
    "dragoes":     dict(m="gosta de dragões", f="gosta de dragões", nome="a paixão por dragões",
                        tipos=["Dragão"], tags=[],
                        extras=["Charizard", "Gyarados", "Aerodactyl", "Seadra", "Horsea"]),
    "ciencia":     dict(m="gosta de ciência", f="gosta de ciência", nome="a curiosidade científica",
                        tipos=["Venenoso"], tags=[],
                        extras=["Porygon", "Magneton", "Magnemite", "Koffing", "Weezing",
                                "Grimer", "Muk", "Ditto", "Mewtwo", "Electrode",
                                "Omanyte", "Kabuto"]),
    "animais":     dict(m="ama animais", f="ama animais", nome="o amor pelos animais",
                        tipos=["Normal"], tags=["fofo"],
                        extras=["Growlithe", "Arcanine", "Persian", "Ponyta", "Tauros"]),
    "dormir":      dict(m="gosta de dormir", f="gosta de dormir", nome="o amor pelo sono",
                        tipos=[], tags=["dorminhoco"]),
    "comer":       dict(m="gosta de comer", f="gosta de comer", nome="o amor pela comida",
                        tipos=[], tags=["guloso"]),
    "musica":      dict(m="gosta de música", f="gosta de música", nome="a paixão pela música",
                        tipos=[], tags=["artistico"], extras=["Electabuzz", "Hitmonlee"]),
    "esportes":    dict(m="gosta de esportes", f="gosta de esportes", nome="a paixão por esportes",
                        tipos=["Lutador"], tags=["esportivo"]),
    "historia":    dict(m="gosta de história", f="gosta de história", nome="o interesse por história",
                        tipos=[], tags=["antigo"]),
}

PERSONALIDADE = list(CARACTERISTICAS)[:22]
INTERESSES = list(CARACTERISTICAS)[22:]

TEXTO_PARA_CHAVE = {}
for chave, c in CARACTERISTICAS.items():
    TEXTO_PARA_CHAVE[c["m"]] = chave
    TEXTO_PARA_CHAVE[c["f"]] = chave

NOMES_F = """Ana Maria Júlia Beatriz Larissa Camila Fernanda Gabriela Letícia Mariana Isabela
Luana Vitória Sofia Alice Helena Valentina Laura Manuela Giovana Yasmin Lívia Clara Cecília
Lorena Bianca Carolina Raquel Débora Priscila Tainá Jéssica Natália Patrícia Renata Sabrina
Vanessa Aline Bruna Daniela Eduarda Flávia Heloísa Ingrid Joana Karen Lúcia Mirela Nathália
Paula Rafaela Sara Tatiana Úrsula Viviane Érica Quitéria Queila Antônia Conceição Francisca Iracema Jaqueline
Kelly Luíza Márcia Nayara Pietra Rebeca Simone Thaís Elis Rosa Zélia Maísa Ayla Iara""".split()

NOMES_M = """João Pedro Lucas Gabriel Mateus Rafael Gustavo Felipe Bruno Thiago Daniel Leonardo
Rodrigo Eduardo Vinícius Henrique Caio Diego André Fábio Marcelo Ricardo Sérgio Antônio
José Francisco Paulo Carlos Luiz Raimundo Benedito Heitor Arthur Davi Bernardo Samuel
Miguel Enzo Murilo Otávio Renan Igor Júlio Kauã Luan Nicolas Wesley Wellington Yuri Zeca
Ícaro Erick Hendrick Cauê Ítalo Joaquim Benício Emanuel Breno Elias Fabrício Gilberto
Hugo Inácio Jonas Kevin Márcio Natan Osvaldo Rômulo Severino Tiago Valter Quirino Ézio""".split()

SILABAS = ["ma", "ri", "lu", "ca", "to", "ne", "sa", "bi", "jo", "li", "ra", "de", "vi",
           "ta", "no", "ga", "le", "mi", "ro", "su", "fe", "ze", "pa", "ni", "ke", "dá",
           "ê", "lé", "bru", "tri", "cla", "fla", "nan", "ton", "xa", "yu", "wil", "hel"]
