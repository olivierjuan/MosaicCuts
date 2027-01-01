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
- [Simulating classic mosaics with graph cuts.pdf](Simulating%20classic%20mosaics%20with%20graph%20cuts.pdf) : référence pour la génération des couches candidates et leur assemblage.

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

### 2. Génération des couches candidates

Une tuile candidate est associée à chaque emplacement potentiel. Ces tuiles sont réparties dans plusieurs couches qui peuvent partager des centres :

- une tuile peut appartenir à plusieurs couches ;
- les tuiles d'une même couche ne se chevauchent pas ;
- les tuiles sont choisies afin de réduire l'espace entre elles.

Cette étape fournit plusieurs assemblages locaux imparfaits qui serviront de candidats.

### 3. Assemblage des couches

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
    smoothness_weight=1,
    stitching_weight=0.015,
).render(image)

result.save("mosaic.png")
```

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
- génération de couches candidates (disjointes par défaut ; non disjointes avec `--variant 2010`) ;
- packing de 2007 par défaut : couches disjointes, stitching sur l'aire des joints (A_s, O_sr) ;
- stitching des couches avec la liaison BK MaxFlow ;
- extension native nanobind ;
- coûts orientés d'alignement et d'évitement ;
- coûts exacts R/B accélérés par Numba ;
- tables intégrales rotatives pour les régions R/B ;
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

Ce GIF représente par défaut les mosaïques successives obtenues après chaque amélioration de stitching.

Pour capturer séparément les champs d'orientation après chaque alpha-expansion :

```bash
python -m mosaiccuts \
  --input image.jpg \
  --output mosaic.png \
  --gif stitching.gif \
  --gif-expansions expansion.gif
```

Le packing suit par défaut le papier de 2007 (*Simulating Classic Mosaics with Graph Cuts*,
EMMCVPR), comme le code d'origine des auteurs : couches candidates disjointes, stitching qui
minimise l'aire des joints plus `wg·Σ|g|` sous les tuiles (`--gradient-weight`, 1 par défaut).
`--variant 2010` utilise l'énergie de l'éq. 4 du papier de 2010, qui laisse beaucoup plus de joints
avec les poids actuels. L'étape d'orientation est la même dans les deux cas.

Réglage de l'orientation : `--smoothness-weight` (1 par défaut ; plus haut, le champ devient plus
régulier, puis constant) et `--orientation-neighborhood grid`, 10 à 20 fois plus rapide que `ring`
pour un rendu proche.

Benchmark reproductible :

```bash
python benchmarks/benchmark.py --sizes 64 128 256 --tile-size 8 --orientations 16
```