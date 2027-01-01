# MosaicCuts

MosaicCuts est un projet de réimplémentation en Python de la méthode de génération de mosaïques classiques décrite dans **“Generating Classic Mosaics with Graph Cuts”**.

Le projet vise à produire une mosaïque à partir d'une image tout en conservant les propriétés suivantes :

- alignement des tuiles sur les contours significatifs ;
- variation régulière des orientations ;
- réduction des espaces entre tuiles ;
- évitement des fortes discontinuités ;
- absence totale de recouvrement entre tuiles ;
- fonctionnement entièrement automatique, sans saisie utilisateur.

Python gère intégralement les images, les tableaux NumPy, les gradients, la géométrie des tuiles, les coûts, les couches candidates et le rendu. C/C++ est limité aux bibliothèques officielles de graph cuts :

- **GCoptimization** pour l'alpha-expansion ;
- **BK MaxFlow** pour les coupures binaires.

Python construit les matrices de coûts puis transmet à C++ uniquement les données numériques nécessaires au solveur. C++ ne lit aucune image, ne dépend pas d'OpenCV et ne contient aucune logique de rendu.

## Papiers de référence

Le dépôt contient les deux publications suivantes :

- [Generating classic mosaics with graph cuts.pdf](Generating%20classic%20mosaics%20with%20graph%20cuts.pdf) : spécification principale de l'implémentation ;
- [Simulating classic mosaics with graph cuts.pdf](Simulating%20classic%20mosaics%20with%20graph%20cuts.pdf) : papier préliminaire. L'implémentation suit la version 2010 par défaut ; le stitching 2007 (aire de joint + `wg`, Table 1) est disponible avec `stitching="2007"`. Le champ d'orientation utilise par défaut le voisinage 4-connexe du papier 2007 (`orientation_neighborhood="grid4"`) ; le disque `sqrt(2)*tSize` du papier 2010 (`"paper"`) compte environ `pi*tSize²` voisins par pixel et reste disponible, beaucoup plus lent.

La feuille de route détaillée se trouve dans [ROADMAP.md](ROADMAP.md).

Une spécification distillée pour agents est disponible dans [CLAUDE_DISTILLATION.md](CLAUDE_DISTILLATION.md).

## Principe de l'algorithme

Le pipeline est divisé en trois étapes principales.

### 1. Calcul du champ d'orientation

Chaque pixel reçoit une orientation candidate parmi un ensemble discret, généralement 32 orientations réparties sur `[0, π/2)`.

L'énergie combine :

- un terme d'alignement aux différences de couleur locales ;
- un terme d'évitement des forts gradients ;
- un terme de régularité entre orientations voisines.

Cette étape est optimisée par alpha-expansion avec GCoptimization.

### 2. Placement direct des tuiles (par défaut, `placement="lns"`)

Par défaut, les tuiles sont placées sans couches ni stitching : on minimise directement l'énergie 2010 (éqs. 15/16) sur les candidats (centre, orientation), soit les centres où `D_p(phi*_p) < gap_weight` et dont au moins `min_tile_visibility` de la tuile est dans l'image.

- départ : remplissage glouton, candidats les moins coûteux d'abord ;
- recherche à grand voisinage : l'image est découpée en fenêtres carrées ; les candidats centrés dans une fenêtre sont réoptimisés exactement par un PLNE (HiGHS via `scipy.optimize.milp`), le reste étant fixé ; une fenêtre ne garde jamais une solution moins bonne ;
- les fenêtres de même couleur d'un damier 2×2 n'interagissent pas et sont résolues en parallèle ; chaque passe décale la grille d'une demi-fenêtre ;
- arrêt quand une passe gagne moins de 0,01 % de l'énergie (ou après `max_sweeps` passes) ;
- taille de fenêtre par défaut : environ 45 000 paires de candidats en interaction (chevauchement ou lissage) par fenêtre, soit 89 px pour `tile_size=30` et 99 px pour `tile_size=9` sur `starry_1` (`lns_window` pour la fixer) ; `lns_time_limit` secondes au plus par fenêtre (5 par défaut) ;
- `orientation_slack=K` autorise les labels `phi*_p ± K` (placement et orientation conjoints) ; la recherche part du résultat à champ fixé et ne peut donc pas faire pire.

Sur `starry_1` (867×691, 32 orientations, énergie 2010), le placement direct atteint une énergie plus basse que couches + stitching, beaucoup plus vite : -1 131 773 en 85 s (CLI complète, champ d'orientation compris) contre -1 127 075 en 270 s (stitching seul) avec `tile_size=9`, et -400 593 en 42 s contre -394 468 en 1631 s avec `tile_size=30` (placement seul, hors champ d'orientation).

Le nombre de paires règle le temps de résolution d'une fenêtre mieux que le nombre de centres : avec `tile_size=30`, un candidat interagit avec environ 225 autres, contre 55 avec `tile_size=9`. Avec `tile_size=9`, les fenêtres de 96 px atteignent -1 130 789 en 68 s, contre -1 130 024 en 73 s pour l'ancien réglage (48 px, environ 200 centres). Elles atteignent souvent la limite de temps : `lns_time_limit=30` donne -1 134 214 en 240 s. Avec `tile_size=30`, la limite n'est pas atteinte et 30 s ne change rien.

#### Variante avec borne : génération de colonnes (`placement="colgen"`)

`placement="colgen"` lance d'abord la recherche par fenêtres, puis une génération de colonnes à la manière du *cutting stock* (décomposition de Dantzig-Wolfe par blocs, voir `column_generation.md`) :

- l'image est découpée en blocs carrés (`colgen_block`, par défaut la taille de fenêtre) ; un candidat appartient au bloc qui contient son centre ;
- une colonne est un motif : un ensemble sans chevauchement de candidats d'un bloc, de coût égal à son énergie exacte dans le bloc ;
- le maître choisit un motif par bloc, avec une contrainte par clique de pixels partagée entre blocs et une variable de lissage par paire de tuiles voisines de blocs différents ; en nombres entiers, son objectif est exactement l'énergie 2010 ;
- le pricing résout un PLNE par bloc, en parallèle, aux prix duaux du maître (lissage de Wentges) ; ses bornes duales donnent une borne inférieure lagrangienne valide ;
- arrêt quand le maître et la borne se rejoignent à 0,01 % près, ou après `colgen_max_iterations` itérations ou `colgen_max_time` secondes ; le maître est ensuite résolu en nombres entiers sur les motifs générés, puis la recherche par fenêtres repart de la meilleure solution. Le résultat n'est donc jamais moins bon que `placement="lns"`.

`MosaicResult.lower_bound` (et la CLI) donne alors une borne prouvée sur l'énergie de tout placement sans chevauchement, donc l'écart à l'optimum. Sur un extrait 200×200 de `starry_1` (`tile_size=9`), la CLI atteint -90 943,2 avec une borne de -90 945,1 (écart prouvé 0,002 %) en 3 min 27 s ; c'est l'optimum donné par le PLNE complet de l'extrait. C'est beaucoup plus lent sur une image entière : sur `starry_1` complet, le prototype a mis 44 min pour un écart prouvé de 0,95 %. À réserver aux petites images ou à la certification d'un résultat.

`placement="stitch"` conserve les étapes 3 et 4 ci-dessous (couches + stitching du papier), obligatoires pour `stitching="2007"`.

### 3. Génération des couches candidates (`placement="stitch"`)

Une tuile candidate est associée à chaque emplacement potentiel. Ces tuiles sont réparties dans plusieurs couches qui peuvent partager des centres :

- une tuile peut appartenir à plusieurs couches ;
- les tuiles d'une même couche ne se chevauchent pas ;
- les tuiles sont choisies afin de réduire l'espace entre elles.

Cette étape fournit plusieurs assemblages locaux imparfaits qui serviront de candidats.

Avec `stitching="2007"`, les couches sont disjointes : chaque candidat n'appartient qu'à une seule couche (papier de 2007, §3.3).

### 4. Assemblage des couches (`placement="stitch"`)

Les couches sont combinées progressivement dans une solution courante.

Pour chaque nouvelle couche :

- les tuiles recouvrantes sont représentées par des variables binaires ;
- un graphe est construit ;
- une coupe minimale choisit les tuiles conservées ;
- une solution est acceptée uniquement si elle améliore l'énergie totale.

Cet assemblage utilise BK MaxFlow et minimise simultanément :

- l'espace non couvert ;
- les recouvrements entre tuiles ;
- le passage des tuiles au-dessus de contours forts.

Avec `stitching="2007"`, la coupe minimise l'aire des joints plus `wg·Σ|g|` sous les tuiles conservées (Table 1 du papier de 2007), sans terme de régularité entre orientations.

## Bibliothèques C/C++

Le moteur doit utiliser les implémentations suivantes :

- **GCoptimization** pour les problèmes multi-label ;
- **BK MaxFlow** pour les graphes binaires ;
- **nanobind** pour les bindings d'appel depuis Python ;
- **NumPy** pour les tableaux échangés avec C++ ;
- **Pillow/OpenCV** ou une autre bibliothèque Python pour charger les images ;
- **SciPy/NumPy** pour les tables intégrales, Sobel, le calcul des régions et le rendu.
- **Numba** pour accélérer les boucles géométriques si elles deviennent le point chaud.
- **Tyro** pour l'interface en ligne de commande typée ;
- **Rich** pour les progressions, tableaux et messages de la CLI.

La bibliothèque Python ne doit pas réimplémenter les algorithmes alpha-expansion ou max-flow.

## Architecture prévue

```text
MosaicCuts/
├── mosaiccuts/
│   ├── __init__.py
│   ├── cli.py
│   ├── image.py
│   ├── tiles.py
│   ├── orientation.py
│   ├── placement.py
│   ├── colgen.py
│   ├── layers.py
│   └── stitching.py
├── native/
│   ├── CMakeLists.txt
│   ├── alpha_expansion.cpp
│   ├── maxflow.cpp
│   └── bindings.cpp
├── tests/
│   ├── cpp/
│   └── python/
└── samples/
```

## API Python envisagée

```python
from mosaiccuts import MosaicCuts

result = MosaicCuts(
    tile_size=30,
    orientations=32,
    alignment_weight=-50,
    avoidance_weight=20,
    smoothness_weight=20,  # valeur du papier, pour le voisinage "grid4" ; voir « Réglage de l'orientation »
    gap_weight=1.0,  # coefficient littéral des éqs. 4/15
    stitching="2010",  # ou "2007" (Table 1 du papier 2007, edge_weight) ; alias : variant
    orientation_neighborhood="grid4",  # 2007, ou "paper" : disque sqrt(2)*tSize (2010) ; "ring"/"grid"
    min_tile_visibility=0.5,  # part minimale de la tuile dans l'image
    seed_from_uncovered=True,  # False : pixel de départ tiré dans tout P (2010 §6.2.1)
    placement="lns",  # "colgen" : + génération de colonnes et borne ; "stitch" : couches + stitching (requis pour stitching="2007")
    orientation_slack=0,  # lns/colgen : labels phi* ± K (0 : champ d'orientation fixé)
    # edge_weight : poids wg du gradient pour stitching="2007" (alias : gradient_weight)
).render(image)

result.save("mosaic.png")
print(result.energy, result.lower_bound)  # lower_bound : placement="colgen" seulement
```

`variant` et `gradient_weight` sont les noms de la branche d'origine pour `stitching` et `edge_weight` ; donner les deux avec des valeurs différentes est refusé. `MosaicCuts(variant="2007")` sélectionne aussi `placement="stitch"`, puisque l'énergie de 2007 ne s'applique qu'au pipeline couches + stitching ; avec `stitching="2007"`, `placement="stitch"` doit être explicite.

Interface en ligne de commande envisagée :

```bash
python -m mosaiccuts --input image.jpg --output mosaic.png
```

La CLI sera construite avec **Tyro** à partir de configurations Python typées. Les progressions, tableaux de métriques et erreurs seront rendus avec **Rich**.

## Dépendances prévues

- CMake ;
- compilateur C++17 ;
- nanobind ;
- NumPy ;
- Pillow ou OpenCV ;
- SciPy ;
- Tyro ;
- Rich ;
- GCO-v3 ;
- BK MaxFlow.

## Validation

La validité du résultat sera vérifiée sur :

- les tests unitaires C++ ;
- les tests Python de bout en bout ;
- les exemples synthétiques ;
- les images issues des publications ;
- les benchmarks de taille et de mémoire.

Les invariants obligatoires sont :

- aucun chevauchement entre les tuiles finales ;
- aucune tuile hors de l'image ;
- une orientation valide pour chaque tuile ;
- une reproduction identique pour une graine aléatoire donnée ;
- une énergie finale documentée après chaque phase.

## État du projet

Une première implémentation fonctionnelle est disponible :

- chargement des images NumPy/Pillow ;
- gradient Sobel ;
- champ d'orientation via GCoptimization et alpha-expansion ;
- rasterisation Python des tuiles carrées orientées ;
- packing Python sans chevauchement ;
- génération de couches candidates selon §6.2.1 (couverture de tous les centres éligibles) : non disjointes avec `stitching="2010"`, disjointes avec `stitching="2007"` (alias `variant`) ;
- placement direct par recherche à grand voisinage (PLNE par fenêtre, HiGHS), par défaut ;
- génération de colonnes par blocs avec borne inférieure prouvée (`placement="colgen"`) ;
- stitching des couches selon les éqs. 13–16 avec la liaison BK MaxFlow (`placement="stitch"`) ;
- packing de 2007 (`stitching="2007"`) : stitching sur l'aire des joints (A_s, O_sr), acceptation sur l'éq. 12 ;
- GIF du stitching (mosaïques après chaque amélioration) et du champ d'orientation (`--gif`, `--gif-expansions`) ;
- extension native nanobind ;
- coûts orientés d'alignement et d'évitement ;
- coûts exacts R/B accélérés par Numba (chemin par défaut) ;
- tables intégrales rotatives pour les régions R/B (repli `method="sat"` uniquement) ;
- callback Python sur chaque passe alpha-expansion avec énergie courante ;
- CLI Tyro avec affichage Rich ;
- tests des solveurs, de la géométrie et du pipeline synthétique.

Le packaging local est construit avec CMake et scikit-build-core.

## Licences natives

GCO est fourni pour un usage de recherche selon sa licence fournie dans `native/vendor/gco/GCO_README.TXT`. BK MaxFlow est distribué sous GPLv3. Les notices sont regroupées dans [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Une revue de licence est requise avant toute redistribution ou tout usage commercial.

Voir [ROADMAP.md](ROADMAP.md) pour les phases détaillées, les paramètres initiaux, les tests, les benchmarks et l'ordre d'implémentation.

## Exemple

Une mosaïque générée par le pipeline Python à partir de *Starry Night* est disponible dans [samples/starry_comparison_small.png](samples/starry_comparison_small.png).

![Exemple MosaicCuts](samples/starry_comparison_small.png)

Reproduire cet exemple :

```bash
python -m mosaiccuts \
  --input samples/starry_input_small.png \
  --output samples/starry_mosaic_small.png \
  --tile-size 10 \
  --orientations 16 \
  --seed 42
```


Extraire un GIF de la construction du champ d’orientation :

```bash
python -m mosaiccuts \
  --input image.jpg \
  --output mosaic.png \
  --gif expansion.gif \
  --gif-duration 100
```

`--gif` enregistre les mosaïques successives obtenues après chaque amélioration de stitching quand l'étape de stitching a lieu (`--placement stitch`). Sinon (par défaut, `placement="lns"`, sans stitching), il enregistre le champ d'orientation après chaque alpha-expansion, comme les versions antérieures de cette branche. `--gif-expansions` enregistre toujours le champ d'orientation :

```bash
python -m mosaiccuts \
  --input image.jpg \
  --output mosaic.png \
  --placement stitch \
  --gif stitching.gif \
  --gif-expansions expansion.gif
```

Avec `--placement stitch`, deux énergies de packing sont disponibles :

- `--stitching 2010` (défaut) : énergie de l'éq. 4 du papier de 2010 (éqs. 15/16), couches candidates non disjointes ;
- `--stitching 2007` (alias `--variant 2007`, qui sélectionne aussi `--placement stitch`) : papier de 2007 (*Simulating Classic Mosaics with Graph Cuts*, EMMCVPR), comme le code d'origine des auteurs : couches candidates disjointes, stitching qui minimise l'aire des joints plus `wg·Σ|g|` sous les tuiles (`--edge-weight`, alias `--gradient-weight` ; 0,015 par défaut).

Avec `gap_weight = 1`, l'énergie de 2010 laisse beaucoup plus de joints que celle de 2007 : sur l'extrait de Starry, la couverture mesurée sur la branche d'origine est d'environ 40 à 45 % avec `"2010"`, contre 90 à 100 % avec `"2007"` et `wg` ≤ 1 (`REVIEWS.md`, T10). L'étape d'orientation est la même dans les deux cas.

Réglage de l'orientation : `--smoothness-weight` (`ws`) et `--orientation-neighborhood`. Le défaut, `grid4` (4 voisins par pixel, papier de 2007), est calibré pour `ws = 20`, la valeur du papier. Avec les voisinages denses ou remis à l'échelle (`paper` : disque `sqrt(2)*tSize` du papier de 2010 ; `ring` : anneau clairsemé équivalent ; `grid` : grille 4-connexe remise à l'échelle), `ws = 20` écrase le terme de données et le champ devient constant : les utiliser avec `ws = 1` (`REVIEWS.md`, T11). `grid` est 10 à 20 fois plus rapide que `ring` pour un rendu proche. Les réglages de la branche d'origine se retrouvent avec `--smoothness-weight 1 --orientation-neighborhood ring --iterations 5`.

Benchmark reproductible :

```bash
python benchmarks/benchmark.py --sizes 64 128 256 --tile-size 8 --orientations 16
```