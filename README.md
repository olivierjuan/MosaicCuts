# MosaicCut

MosaicCut est un projet de réimplémentation en Python de la méthode de génération de mosaïques classiques décrite dans **“Generating Classic Mosaics with Graph Cuts”**.

Le projet vise à produire une mosaïque à partir d'une image tout en conservant les propriétés suivantes :

- alignement des tuiles sur les contours significatifs ;
- variation régulière des orientations ;
- réduction des espaces entre tuiles ;
- évitement des fortes discontinuités ;
- absence totale de recouvrement entre tuiles ;
- fonctionnement entièrement automatique, sans saisie utilisateur.

Les opérations coûteuses seront réalisées en C/C++ : géométrie des tuiles, calcul des coûts, génération des couches et optimisations graph cut. Python servira d'interface publique, de couche d'image et d'outil de configuration.

## Papiers de référence

Le dépôt contient les deux publications suivantes :

- [Generating classic mosaics with graph cuts.pdf](Generating%20classic%20mosaics%20with%20graph%20cuts.pdf) : spécification principale de l'implémentation ;
- [Simulating classic mosaics with graph cuts.pdf](Simulating%20classic%20mosaics%20with%20graph%20cuts.pdf) : référence pour la génération des couches candidates et leur assemblage.

La feuille de route détaillée se trouve dans [ROADMAP.md](ROADMAP.md).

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

Une tuile candidate est associée à chaque emplacement potentiel. Ces tuiles sont réparties dans plusieurs couches disjointes :

- une tuile ne peut appartenir qu'à une couche ;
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
- **pybind11** pour la liaison Python/C++ ;
- **OpenCV** pour l'entrée, les gradients et le rendu ;
- **NumPy** pour les tableaux échangés avec Python.

L'implémentation ne doit pas reposer sur une réimplémentation Python des boucles de graph cut.

## Architecture prévue

```text
MosaicCut/
├── src/
│   ├── image.hpp/cpp
│   ├── tile.hpp/cpp
│   ├── orientation_field.hpp/cpp
│   ├── mosaic_layers.hpp/cpp
│   ├── stitching.hpp/cpp
│   ├── graph_cuts.hpp/cpp
│   └── bindings.cpp
├── mosaiccut/
│   ├── __init__.py
│   ├── cli.py
│   └── pipeline.py
├── tests/
│   ├── cpp/
│   └── python/
└── samples/
```

## API Python envisagée

```python
from mosaiccut import MosaicCut

result = MosaicCut(
    tile_size=30,
    orientations=32,
    alignment_weight=-50,
    avoidance_weight=20,
    smoothness_weight=20,
    stitching_weight=0.015,
).render(image)

result.save("mosaic.png")
```

Interface en ligne de commande envisagée :

```bash
python -m mosaiccut \
  --input image.jpg \
  --output mosaic.png \
  --tile-size 30 \
  --orientations 32 \
  --layers 100 \
  --iterations 200
```

## Dépendances prévues

- CMake ;
- compilateur C++17 ;
- Eigen ;
- OpenCV ;
- pybind11 ;
- NumPy ;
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

Le dépôt contient actuellement les publications de référence et la feuille de route. L'implémentation C++/Python reste à développer.

Voir [ROADMAP.md](ROADMAP.md) pour les phases détaillées, les paramètres initiaux, les tests, les benchmarks et l'ordre d'implémentation.