# Model d'expected goals (xG) amb StatsBomb Open Data

Projecte d'Aprenentatge Computacional (UAB, 2026-27), proposta 2, *Football analyst: the xG model*.

**Objectiu.** Estimar la probabilitat que un xut acabi en gol a partir del que se sap en el moment del xut. A més, agrupem els jugadors pel seu estil de xut i busquem jugadors semblants.

**Resultat en breu**

- **Model recomanat:** regressió logística sense balanceig, calibrada amb Platt.
- **Test** (6.867 xuts de partits mai vistos): log loss 0,272, AUC 0,797, ECE 0,006. L'xG de StatsBomb, que fem servir com a referència, treu 0,265 / 0,806.
- La logística és **millor que el random forest amb seguretat estadística** i **empata amb el gradient boosting** (bootstrap per partits). Com que el rendiment és el mateix, triem el model més simple, interpretable i robust.
- **Fora de distribució** (entrenat amb lligues, avaluat amb els Mundials): log loss 0,258, AUC 0,791.
- **Clustering:** amb les dades actuals només hi ha dos estils de rematador estables, "xutadors de segona línia" i "rematadors d'àrea". El cercador de jugadors semblants troba el mateix jugador entre els 5 primers 4 vegades més sovint que l'atzar.

Totes les xifres surten dels fitxers inclosos al repositori (`data/processed/`, `reports/` i `outputs/`). Quan una xifra és d'una execució anterior amb el dataset petit, s'indica.

---

## Contingut

1. [Dades](#dades)
2. [Exploració](#exploració)
3. [Com executar-ho](#com-executar-ho)
4. [Resultats actuals](#resultats-actuals)
5. [Registre de decisions](#registre-de-decisions)
6. [Estructura del repositori](#estructura-del-repositori)
7. [Pendents](#pendents)

---

## Dades

- **Font:** [StatsBomb Open Data](https://github.com/statsbomb/open-data), descarregades amb [`statsbombpy`](https://github.com/statsbomb/statsbombpy).
- **Competicions** (`pipeline/config.py`): totes les temporades modernes de La Liga de l'open data (2004/05 a 2020/21), la Premier League 2015/16 i els Mundials de 2018 i 2022.
- **Mida:** 34.180 xuts de 1.374 partits. Són gol l'11,6% (`data/processed/run_report.json`). S'ha descartat un xut amb coordenades fora del camp.

| Competició | Xuts | Partits | % gols |
|---|---:|---:|---:|
| La Liga (17 temporades) | 21.153 | 866 | 12,5% |
| Premier League 2015/16 | 9.907 | 380 | 10,0% |
| Mundial 2018 | 1.667 | 64 | 9,4% |
| Mundial 2022 | 1.453 | 64 | 11,6% |

**Què cal saber de les dades**

- **Biaix cap al Barça.** De La Liga, l'open data només té els partits del Barça, excepte la temporada 2015/16, que és completa (380 partits). La Premier 2015/16 també és completa. Tot i això, el Barça encara fa el 39% dels xuts de La Liga i el 24% del total.
- **Penals (388).** Acaben en gol el 78% de les vegades, davant del 11% de la resta de xuts. Els traiem del model (vegeu [D2a](#d2a-s3--eliminar-soroll-balancejar-i-ajustar-els-pesos)).
- **Variables que no fem servir mai com a entrada** (`NON_FEATURE_COLUMNS` a `pipeline/features.py`):
  - `statsbomb_xg`: és la predicció de StatsBomb i només la fem servir com a referència.
  - `outcome`: és d'on surt el target.
  - `end_x` i `end_y`: només es coneixen després del xut.
- **Unitats.** Les distàncies són en unitats del camp de StatsBomb (120 × 80, aproximadament iardes).

---

## Exploració

`eda.py` genera les figures a `reports/figures/`. Totes, excepte la del tipus de xut, es fan sense penals.

| Distància a porteria (tots els xuts) | Xuts | % gols |
|---|---:|---:|
| 0–6 | 981 | 46% |
| 6–12 | 7.343 | 22% |
| 12–18 | 8.293 | 14% |
| 18–25 | 8.706 | 6% |
| 25–35 | 7.913 | 3% |
| >35 | 944 | 2% |

- **Distància** (`gol_per_distancia.png`). La taxa de gol passa del 54% a menys de 5 unitats al 24% entre 5 i 10, i queda per sota del 5% a partir de 25. La caiguda és molt forta els primers metres i després s'aplana. Per això la logística inclou `log_distance` i `distance_sq`: una recta no reprodueix aquesta forma.
- **Angle de visió de la porteria** (`gol_per_angle.png`). Del 4% amb menys de 20 graus al 43% amb més de 60. L'angle aporta informació que la distància sola no té: un xut des de prop de la línia de fons té poc angle i entra poc. La meitat dels xuts (16.606) es fan amb un angle d'entre 10 i 20 graus, on la taxa és només del 4%.
- **Mapa de xuts** (`mapa_xuts.png`). El 60% dels xuts es fan dins de l'àrea gran, però hi cau el 86% dels gols.
- **Part del cos** (`gol_per_part_cos.png`). Peu esquerre 11,1%, cap 11,0%, peu dret 10,5%. Els caps es fan molt més a prop (distància mediana de 9,7, davant de 20-21 amb el peu), així que a igual distància un cap és molt menys efectiu. Amb el dataset petit semblava que l'esquerra entrava més que la dreta, però amb les dades actuals i sense Messi la diferència desapareix (9,8% davant de 10,3%).
- **Tipus de xut** (`gol_per_tipus_xut.png`). Els penals entren el 78% de les vegades, set vegades més que els xuts en joc (11,0%). Les faltes directes entren només el 7,3%, perquè es xuten de lluny (distància mediana de 28) i amb barrera.
- **Com comença la jugada** (`gol_per_patro_joc.png`). Els contraatacs acaben en gol el 17,1% de les vegades, davant de l'11,7% del joc normal. Els córners es queden en el 8,8%, tot i que es xuta més a prop (distància mediana de 12,2): la defensa està col·locada i molts xuts són de cap.

---

## Com executar-ho

```bash
conda env create -f environment.yml && conda activate projecte-xg   # o bé: pip install -r requirements.txt

python main.py                  # 1. descarrega i genera data/processed/shots.csv (--max-matches 5 per provar)
python eda.py                   # 2. exploració → reports/figures/
python -m models.train          # 3. S2: comparació amb GroupKFold → reports/w2_*.csv
python run_setmana3.py          # 4. S3: 7 famílies × 3 balancejos, calibratge i test → outputs/
python run_clustering.py        # 5. S3: clustering de jugadors i cercador → outputs/clustering/
python run_clustering.py --player Messi   # cercador de jugadors semblants a un jugador
python run_robustesa.py         # 6. S3: partició aleatòria vs per partit i bootstrap → outputs/robustesa/
```

La descàrrega dels 1.374 partits es fa en paral·lel (`DOWNLOAD_WORKERS` a `pipeline/config.py`).

---

## Resultats actuals

Dataset ampliat, sense penals: 33.792 xuts. Partició 60/20/20 per partit: 20.130 xuts per entrenar, 6.795 per validar i calibrar i 6.867 per al test.

**Test** (`outputs/test_results.csv`, figures a `outputs/figures/`)

| Model | Balanceig | Log loss | Brier | AUC | ECE |
|---|---|---:|---:|---:|---:|
| Constant (taxa de train) | – | 0,333 | 0,093 | 0,500 | 0,007 |
| **Logística (C=10)** | cap | **0,272** | **0,078** | **0,797** | 0,006 |
| Gradient boosting | cap | 0,274 | 0,079 | 0,794 | **0,004** |
| Random forest | class_weight | 0,277 | 0,080 | 0,792 | 0,014 |
| SVM | class_weight | 0,280 | 0,080 | 0,782 | 0,007 |
| Arbre de decisió | cap | 0,282 | 0,081 | 0,776 | 0,005 |
| kNN | undersample | 0,286 | 0,082 | 0,768 | 0,006 |
| Naive Bayes | undersample | 0,306 | 0,088 | 0,734 | 0,030 |
| StatsBomb (referència) | – | 0,265 | 0,075 | 0,806 | 0,009 |

L'xG mitjà de la logística al test és 0,103, i la taxa real de gols és 0,104.

**Bootstrap per partits** (`outputs/robustesa/bootstrap_*.csv`, 2.000 remostrejos dels partits del test). Remostregem partits i no xuts, perquè els xuts d'un mateix partit no són independents. Les diferències són aparellades: a cada remostreig es comparen els models sobre els mateixos partits.

| Model | Log loss (IC 95%) | Diferència amb la logística (IC 95%) | % remostrejos en què supera la logística |
|---|---:|---:|---:|
| StatsBomb | 0,265 (0,249–0,281) | −0,008 (−0,013 a −0,003) | 100% |
| **Logística** | **0,272 (0,257–0,289)** | – | – |
| Gradient boosting | 0,274 (0,258–0,290) | +0,002 (−0,000 a +0,004) | 7% |
| Random forest | 0,277 (0,261–0,293) | +0,004 (+0,001 a +0,007) | 0% |
| SVM | 0,280 (0,264–0,297) | +0,008 (+0,005 a +0,011) | 0% |
| Arbre de decisió | 0,282 (0,267–0,298) | +0,010 (+0,006 a +0,014) | 0% |
| kNN | 0,286 (0,271–0,302) | +0,013 (+0,010 a +0,017) | 0% |
| Naive Bayes | 0,306 (0,290–0,324) | +0,034 (+0,028 a +0,040) | 0% |

**Fora de distribució: entrenat amb les lligues, avaluat amb els Mundials** (`outputs/ood_results.csv`)

| Model | Log loss | AUC |
|---|---:|---:|
| Gradient boosting | 0,258 | 0,793 |
| Logística | 0,258 | 0,791 |
| Random forest | 0,261 | 0,787 |
| SVM | 0,265 | 0,778 |

Els resultats per competició són a `outputs/per_competition.csv` i `outputs/figures/by_competition.png`.

---

## Registre de decisions

Cada decisió segueix el format **problema → proposta → evidència → decisió**. Les decisions estan en ordre cronològic. D1, D2a i D2b es van prendre amb el **dataset petit** (La Liga 2020/21 i els dos Mundials: 3.959 xuts de 163 partits), i les seves xifres no es poden reproduir amb les dades actuals. D2c les revisa amb el dataset ampliat.

### S1 — Partició i baseline

- **Problema.** Els xuts d'un mateix partit comparteixen equip, rival i marcador, així que no són independents. Amb una partició aleatòria, el model veuria el mateix partit a train i a test.
- **Proposta.** Fer totes les particions agrupades per `match_id`: `GroupKFold` a la S2 i `GroupShuffleSplit` 60/20/20 a la S3 (`pipeline/modeling/splits.py`). Com a baseline, una logística amb només distància i angle.
- **Evidència.** Baseline amb el dataset petit (CV de 5 folds per partit): log loss 0,289, AUC 0,743.
- **Comprovació: quant ens enganyaria una partició aleatòria?** (`run_robustesa.py`, `outputs/robustesa/particio_resum.csv`). Fem la mateixa CV de 5 folds amb les dues particions i 10 llavors.

| Model | Partició | Log loss petit (± desv.) | Log loss ampliat (± desv.) |
|---|---|---:|---:|
| Logística | aleatòria | 0,2754 ± 0,0007 | 0,2834 ± 0,0001 |
| Logística | per partit | 0,2757 ± 0,0009 | 0,2834 ± 0,0001 |
| Random forest sense límit | aleatòria | 0,3247 ± 0,0068 | 0,3316 ± 0,0022 |
| Random forest sense límit | per partit | 0,3253 ± 0,0062 | 0,3303 ± 0,0023 |

  Amb el dataset petit, la partició aleatòria sortia una mica més optimista (menys de 0,001 de log loss). Amb el dataset ampliat, la diferència desapareix del tot. Això passa perquè les nostres variables descriuen només el xut (posició, part del cos, situació) i no el partit, així que el model no pot "reconèixer" un partit que ja ha vist.
- **Decisió.** Mantenim la partició per partit. No costa res, és l'única correcta, i ens protegeix si més endavant afegim variables de context del partit.

### D1 (S2) — Quin model supervisat, i com l'avaluem?

- **Problema.** Només l'11% dels xuts són gol. Un model que sempre digui "no gol" encerta el 89% dels casos, així que l'accuracy no serveix.
- **Proposta.** Avaluar probabilitats i no encerts: log loss, Brier, AUC i calibratge.
- **Evidència** (dataset petit, `reports/w2_metriques.csv`, CV per partit):

| Model | Log loss | Brier | AUC | xG total / gols reals |
|---|---:|---:|---:|---:|
| Baseline (dist+angle) | 0,289 | 0,082 | 0,743 | 388 / 389 |
| Gradient boosting | 0,287 | 0,081 | 0,754 | 378 / 389 |
| **Logística completa** | **0,276** | **0,078** | **0,776** | 388 / 389 |
| StatsBomb (referència) | 0,261 | 0,073 | 0,799 | 386 / 389 |

- **Anàlisi d'errors** (`reports/w2_errors.csv`). Els pitjors errors són gols de molt lluny amb xG < 0,02 (Bruno Fernandes, Carrasco, Coutinho) i ocasions sota pals que no van entrar (Piqué, Griezmann). L'xG de StatsBomb també falla en aquests casos, perquè tampoc no sap on eren els defenses ni el porter.
- **Decisió.** Logística completa, triada amb mètriques de probabilitat.
- **Per què no avaluem amb llindars.** Un model d'xG ha de donar una probabilitat, no dir "gol" o "no gol" (el que el professor anomena "eliminar la dualitat 1/0"). Un xut amb xG 0,3 que no entra no és un error: de cada 10 xuts així, n'haurien d'entrar uns 3.
- **Anàlisi complementària amb llindars** (`confusio.py`, `llindars.py`, `reports/llindars.csv`, dataset petit). Només serveix per il·lustrar el desequilibri de classes, no per triar el model.

| Llindar | Precisió | Recall | F1 | Gols predits (reals: 389) |
|---:|---:|---:|---:|---:|
| 0,10 | 0,22 | 0,69 | 0,34 | 1.202 |
| 0,18 | 0,34 | 0,46 | 0,39 | 525 |
| 0,30 | 0,44 | 0,26 | 0,33 | 230 |
| 0,50 | 0,57 | 0,10 | 0,17 | 70 |

  Amb el llindar de 0,5 el model només "detecta" el 10% dels gols, perquè gairebé cap xut té més d'un 50% de probabilitat de gol. Si un ús concret necessita un llindar (per exemple, marcar les ocasions clares en un informe), es tria després, sobre les probabilitats calibrades, i no canvia el model.

### D2a (S3) — Eliminar soroll, balancejar i ajustar els pesos

Respon a les correccions del professor: "dataset més balancejat / eliminar soroll / 60-20-20 / weights / més models".

- **Problema.** (1) Els penals són una població a part i distorsionen el que el model aprèn de la distància i l'angle. (2) Hi ha poca proporció de gols. (3) Volem saber si algun altre model supera la logística.
- **Proposta** (`run_setmana3.py`, `models/setmana3/`).
  - Treure els penals.
  - Partició 60/20/20 per partit.
  - 7 famílies de models (logística, kNN, RF, GB, SVM, arbre i Naive Bayes), cadascuna amb una graella d'hiperparàmetres.
  - 3 estratègies de balanceig: `undersample`, `class_weight="balanced"` i cap.
  - Calibrar amb Platt sobre la validació i triar per la log loss calibrada de validació.
- **Evidència 1: el balanceig distorsiona les probabilitats i el calibratge ho corregeix** (`outputs/search_validation.csv`, `outputs/figures/strategy_comparison.png`).

| Estratègia | Millor log loss de validació sense calibrar, petit → ampliat | Calibrada, petit → ampliat |
|---|---:|---:|
| Cap | 0,262 → 0,274 | **0,259 → 0,274** |
| `class_weight` | 0,273 → 0,283 | 0,260 → 0,274 |
| `undersample` | 0,578 → 0,544 | 0,262 → 0,275 |

  Un model entrenat amb un 50% de gols prediu probabilitats unes 5 vegades massa altes. Un cop calibrades, les tres estratègies queden pràcticament empatades, i no balancejar és lleugerament millor en els dos datasets.
- **Evidència 2: test i bootstrap amb el dataset petit.** El RF (0,270) i el GB (0,274) tenien una log loss una mica més baixa que la logística (0,277), però amb només 33 partits de test les diferències no eren significatives (intervals de ±0,05). La logística era la que generalitzava millor de la Lliga als Mundials.
- **Problema detectat.** Amb el dataset petit, els models subestimaven els gols un 13% al test (xG mitjà de 0,087 davant d'una taxa de 0,100). La causa era la partició: la validació tenia només un 8,4% de gols, i el calibratge de Platt n'aprenia la taxa. Amb tan pocs partits, la taxa canvia molt d'una partició a una altra.
- **Decisió.** Logística sense balanceig. Empatava amb els millors, generalitzava millor i és interpretable. Calia més dades per confirmar-ho (vegeu D2c).

### D2b (S3) — Clustering de jugadors i cercador de jugadors semblants

> **Encara amb el dataset petit.** `run_clustering.py` no s'ha tornat a executar després de l'ampliació (vegeu [Pendents](#pendents)).

- **Problema.** L'xG valora xuts, però un analista vol entendre jugadors: quins tipus de rematador hi ha, i quin jugador s'assembla a un altre (per exemple, per buscar un substitut).
- **Proposta** (`models/setmana3/clustering.py`, `run_clustering.py`).
  - **Perfil d'estil** de cada jugador amb ≥10 xuts sense penals (78 jugadors), amb 10 variables: distància mitjana, angle mitjà, % de xuts fora de l'àrea, % de cap, % amb l'esquerra (sobre els xuts amb el peu), % de primer toc, % sota pressió, % d'un contra un, % de jugades a pilota aturada i xG mitjà per xut.
  - L'**xG per xut surt del nostre model**, calculat out-of-fold per partit, de manera que cap xut rep la predicció d'un model que l'ha vist entrenant. No fem servir l'xG de StatsBomb.
  - **Els gols menys l'xG no entren al clustering**: amb 10-20 xuts és pur soroll. Només els fem servir per descriure els clústers.
  - KMeans sobre les variables estandarditzades, comparat amb clustering jeràrquic (Ward). El cercador fa servir els veïns més propers en el mateix espai.
- **Evidència 1: quants clústers?** (`outputs/clustering/seleccio_k.csv`)

| k | Silueta KMeans | Silueta Ward | Estabilitat (ARI entre llavors) |
|---|---:|---:|---:|
| **2** | **0,34** | 0,34 | **0,89** |
| 3 | 0,29 | 0,32 | 0,56 |
| 4 | 0,20 | 0,19 | 0,55 |
| 5–8 | ≤0,20 | ≤0,19 | 0,42–0,54 |

  Amb k=2, els dos mètodes coincideixen i els grups són gairebé idèntics canviant la llavor. A partir de k=3, la silueta baixa i els grups canvien d'una execució a una altra.
- **Evidència 2: com són els clústers** (`outputs/clustering/resum_clusters.csv`)

| Clúster | Jugadors | Distància | % fora de l'àrea | % de cap | xG/xut | Gols − xG | Exemples |
|---|---:|---:|---:|---:|---:|---:|---|
| 0: xutadors de segona línia | 54 | 20,9 | 47% | 5% | 0,09 | +0,5 | Messi, Griezmann, Dembélé, Coutinho, Perišić |
| 1: rematadors d'àrea | 24 | 12,7 | 10% | 40% | 0,15 | −0,6 | Giroud, Braithwaite, Mitrović, Lewandowski, Lukaku |

  La primera component del PCA (45% de la variància) separa exactament aquests dos grups.
- **Evidència 3: el cercador troba estils reals?** Ho validem amb una prova de meitats. Dividim els partits de cada jugador en dues meitats disjuntes, fem un perfil amb cada una, i mirem en quina posició surt el mateix jugador entre els 68 perfils de l'altra meitat. Ho repetim 20 vegades (`outputs/clustering/avaluacio_cercador.csv`).

| Variables | Top-1 | Top-5 | Rang mitjà (de 68) |
|---|---:|---:|---:|
| Atzar | 1,5% | 7,4% | 34,5 |
| Només geometria (dist, angle, % fora de l'àrea) | 4,5% | 23,9% | 18,9 |
| Estil complet sense xG | 12,1% | 31,6% | 18,2 |
| **Estil complet + xG per xut** | **12,8%** | **31,6%** | **18,2** |

  Les variables d'estil (cap, peu, pressió...) aporten molt més que la geometria. L'xG per xut gairebé no hi suma res, perquè ja depèn de la distància i l'angle.
- **Exemples** (`outputs/clustering/exemples_cercador.csv`):
  - **Modrić →** Rakitić, De Bruyne, Kroos, Cristiano Ronaldo, Bruno Fernandes: migcampistes que xuten de fora de l'àrea.
  - **Mbappé →** Neymar, Carrasco, Cavani, Coutinho, Sarr: atacants de banda i davanters mòbils.
  - **Messi →** Trincão, Asensio, Cheryshev, Perišić, Dembélé: esquerrans o extrems que xuten des de la frontal.
  - **Griezmann →** Dest, Jordi Alba, Pedri. **Aquí falla:** com que gairebé tota la Lliga del dataset petit és del Barça, els companys d'equip comparteixen context i surten com a "semblants".
- **Limitacions.** Pocs jugadors amb prou xuts (78); no tenim minuts jugats, així que el perfil descriu l'estil i no el volum; i el biaix cap al Barça.
- **Decisió.** k=2 per descriure estils (és l'únic k estable). El cercador fa servir les 10 variables d'estil.

### D2c (S3) — Ampliació del dataset

- **Problema.** Amb 163 partits, la validació i el test tenien 33 partits cadascun. El calibratge aprenia la taxa de gols d'aquests pocs partits, els intervals del bootstrap eren de ±0,05 i no podíem distingir la logística de l'RF i el GB. A més, el 65% dels xuts de la Lliga eren del Barça.
- **Proposta** (`pipeline/config.py`). Afegir totes les temporades modernes de La Liga (2004/05 a 2020/21) i la Premier League 2015/16. Els Mundials es mantenen com a test fora de distribució. Es tornen a executar `run_setmana3.py` i `run_robustesa.py` sense cap altre canvi.
- **Evidència.** Vegeu [Resultats actuals](#resultats-actuals). Comparació amb el dataset petit (els conjunts de test són diferents, així que els valors absoluts no són del tot comparables):

| | Dataset petit | Dataset ampliat |
|---|---:|---:|
| Xuts / partits | 3.959 / 163 | 34.180 / 1.374 |
| Xuts del Barça | 65% de la Lliga | 24% del total |
| Log loss de la logística al test | 0,277 | 0,272 |
| ECE de la logística al test | 0,034 | 0,006 |
| xG mitjà / taxa de gols al test | 0,087 / 0,100 | 0,103 / 0,104 |
| Amplada de l'IC 95% de la log loss | 0,113 | 0,032 |
| RF − logística (IC 95%) | −0,007 (−0,019 a +0,006) | +0,004 (+0,001 a +0,007) |
| GB − logística (IC 95%) | −0,003 (−0,016 a +0,008) | +0,002 (−0,000 a +0,004) |
| StatsBomb − logística | −0,025 | −0,008 |
| Lliga → Mundials, log loss / AUC de la logística | 0,269 / 0,761 | 0,258 / 0,791 |

  - **La subestimació desapareix.** Amb 6.795 xuts de validació, el calibratge ja no depèn de la taxa de gols d'uns pocs partits.
  - **Els intervals són unes 3,5 vegades més estrets.** Ara la logística és millor que l'RF amb seguretat, i empata amb el GB (l'interval inclou el 0).
  - **Fora de distribució**, tots els models milloren molt. El GB atrapa la logística, perquè ara té prou dades per aprendre interaccions sense sobreajustar.
  - **Hiperparàmetre C.** La validació tria C=10 en lloc de C=0,01, perquè amb més dades cal menys regularització. La diferència és mínima (log loss calibrada de 0,2740 davant de 0,2743).
- **Decisió.** Mantenim la **logística sense balanceig** com a model recomanat, ara amb més arguments: és la millor per validació, millor que l'RF amb seguretat, empata amb el GB, està ben calibrada i generalitza als Mundials.

### D3 (S4) — Test fora de distribució i producte final

*Pendent per a la setmana 4. L'experiment Lliga → Mundials de D2c n'és el punt de partida.*

---

## Estructura del repositori

```
main.py                 genera el dataset (S1)
pipeline/               descàrrega, extracció, variables i validació del dataset
  config.py             competicions, rutes i constants del camp
  modeling/             partició 60/20/20, matriu de variables i gràfics (S3)
eda.py                  exploració → reports/figures/
models/train.py         comparació de models de la S2
models/setmana3/        cerca de models i calibratge (experiments_model.py), clustering i cercador (clustering.py)
run_setmana3.py         S3: models supervisats → outputs/
run_clustering.py       S3: clustering i cercador → outputs/clustering/
run_robustesa.py        S3: partició i bootstrap → outputs/robustesa/
confusio.py, llindars.py   anàlisi per llindars (complementària)
data/processed/         shots.csv i run_report.json
reports/                resultats de la S1 i la S2
outputs/                resultats de la S3
```

---

## Pendents

- [ ] Tornar a executar `run_clustering.py` amb el dataset ampliat i actualitzar D2b. Amb molts més jugadors amb ≥10 xuts, probablement sostindria més de dos estils, i hauria de reduir el problema dels companys d'equip del Barça.
- [ ] Tornar a executar `python -m models.train`, `confusio.py` i `llindars.py` amb el dataset ampliat, o indicar clarament que `reports/` és de la S2.
- [ ] Unificar o treure `models/train_iker.py`, `models/run_iker.py` i `proves.py`, que dupliquen part de `models/train.py`.
- [ ] El fitxer `download` conté les regles d'un `.gitignore` (`__pycache__/`, `*.pyc`). Cal canviar-li el nom a `.gitignore`.
- [ ] D3: test fora de distribució i producte final (S4).
