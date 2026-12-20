# Plan d'implémentation - mosaïques classiques avec graph cuts

## Objectif

Réimplémenter en Python l'algorithme décrit dans *Generating Classic Mosaics with Graph Cuts* (Computer Graphics Forum, 2010). Le moteur géométrique et les optimisations graph cut doivent être implémentés en C/C++ et exposés à Python.

Le papier précédent *Simulating Classic Mosaics with Graph Cuts* servira de référence pour la génération des couches candidates et leur assemblage.

## Bibliothèque de graph cuts

Utiliser les bibliothèques officielles suivantes :

- **GCO / GCoptimization** pour l'optimisation multi-label par alpha-expansion ;
- **BK MaxFlow** pour les graphes binaires utilisés lors du stitching.

Le cœur C++ devra compiler séparément les trois composants du pipeline :

1. champ d'orientation ;
2. génération des couches ;
3. assemblage des couches.

Architecture prévue :

```text
Python
  ├── entrée/sortie images
  ├── configuration
  ├── visualisation
  └── métriques

pybind11
  │
C++ MosaicCore
  ├── tables intégrales
  ├── géométrie des tuiles
  ├── GCoptimization
  └── BK MaxFlow
```

## Structure du dépôt

```text
MosaicCut/
├── CMakeLists.txt
├── pyproject.toml
├── README.md
├── ROADMAP.md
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

Dépendances prévues :

- C++17 ;
- CMake ;
- Eigen ;
- OpenCV ;
- pybind11 ;
- NumPy ;
- GCO-v3 ;
- BK MaxFlow.

## Phase 1 : fondations C++

### Structures principales

Créer une structure `Tile` contenant au minimum :

```cpp
struct Tile {
    int center_x;
    int center_y;
    int orientation;
    double average_colour[3];
};
```

Créer une structure `OrientationField` contenant la largeur, la hauteur et un label d'orientation par pixel.

### Géométrie des tuiles

Toutes les tuiles seront carrées et auront initialement la même taille.

Précalculer :

- les pixels couverts par chaque tuile ;
- l'aire de chaque tuile ;
- les régions `R1` à `R4` ;
- les régions `B1` à `B4` ;
- les aires d'intersection entre tuiles.

Rasteriser directement les coins du carré tourné pour déterminer les pixels réellement couverts. Les pixels voisins de la frontière doivent être inclus avec la même convention dans tout le pipeline.

### Tests de géométrie

Ajouter des tests pour :

- les tuiles tournées ;
- les cases de taille impaire ;
- les tuiles en dehors de l'image ;
- l'absence de recouvrement ;
- la symétrie à 90 degrés ;
- les intersections entre tuiles.

## Phase 2 : prétraitement de l'image

1. Lire l'image en RGB.
2. Convertir les valeurs dans l'espace utilisé par les coûts.
3. Calculer le gradient Sobel.
4. Construire des tables intégrales pour :
   - chaque composante RGB ;
   - les carrés des couleurs ;
   - la magnitude du gradient ;
   - le nombre de pixels dans une région.

Les coûts devront être calculés en temps constant indépendamment de la taille de la tuile.

## Phase 3 : champ d'orientation

### Discrétisation

Discrétiser les orientations dans l'intervalle `[0, π/2)`.

Le papier utilise 32 orientations dans l'implémentation finale, tandis que le papier précédent utilisait 16 orientations. La valeur initiale du dépôt sera 32.

### Terme d'alignement

Pour chaque pixel `p` et chaque orientation `φ`, calculer :

```text
D_align(p, φ) =
    we * max(contrast(Ri, Bi), i = 1..4)
```

Le contraste est la différence entre la couleur moyenne d'une région intérieure à la tuile et celle d'une région adjacente située à l'extérieur.

Dans les régions sans forte différence de couleur, l'alignement ne doit pas introduire de biais artificiel.

### Terme d'évitement

Pénaliser les tuiles qui couvrent des contours forts :

```text
D_avoid(p, φ) = wv * sum(gradient_magnitude(tile))
```

Utiliser les tables intégrales pour calculer cette somme en temps constant.

### Terme de lissage

Le coût entre deux orientations utilise la distance modulaire d'angle :

```text
distance(φ1, φ2) =
    min(|φ1 - φ2|, π/2 - |φ1 - φ2|)
```

Ce traitement reflète la symétrie de la tuile carrée.

### Optimisation

Construire un graphe GCoptimization avec :

- un nœud par pixel ;
- 32 labels ;
- les coûts unaires `D_align + D_avoid` ;
- les coûts pairwise modulaires.

L'optimisation initiale utilisera alpha-expansion.

Paramètres initiaux issus du papier :

```text
n_orientations = 32
tile_size      = 30
we             = -50
wv             = 20
ws             = 20
```

Ces valeurs devront être configurables et vérifiées sur plusieurs images.

## Phase 4 : couches candidates

Générer plusieurs couches au lieu de résoudre directement le problème global de packing.

Pour chaque couche :

1. Choisir un pixel aléatoire qui n'appartient encore à aucune couche.
2. Ajouter sa tuile candidate si elle ne chevauche aucune tuile déjà présente dans la couche.
3. Choisir de manière gloutonne une tuile voisine minimisant l'espace restant.
4. Ignorer les tuiles déjà affectées à une autre couche.
5. Continuer jusqu'à épuisement des candidats disponibles.

Les couches doivent satisfaire :

- aucune tuile commune entre deux couches ;
- toute tuile candidate appartient à exactement une couche ;
- aucune intersection interne dans une couche ;
- une couverture aussi dense que possible.

Le nombre initial de couches sera configurable. La génération devra supporter des graines aléatoires pour reproduire les résultats.

## Phase 5 : stitching des couches

Commencer avec une couche aléatoire comme solution courante `M_current`.

Pour chaque itération :

1. Choisir une autre couche aléatoirement.
2. Construire le sous-ensemble des tuiles qui se chevauchent avec la solution courante.
3. Ajouter un nœud par tuile concernée.
4. Affecter le label `0` ou `1` selon la couche d'origine.
5. Construire le graphe binaire avec BK MaxFlow.
6. Ajouter les coûts unaires et pairwise.
7. Calculer la coupe minimale.
8. Conserver la nouvelle solution uniquement si elle améliore l'énergie globale.

Le label doit avoir une signification inversée selon la couche d'origine :

- dans `M_current`, `0` conserve la tuile ;
- dans la nouvelle couche, `1` conserve la tuile.

### Coût unaire

Le coût unaire mesure :

- l'aire recouverte exclusivement par la tuile ;
- la somme des gradients contenus dans la tuile.

```text
cost_unary =
    exclusive_area +
    wg * sum_gradient_magnitude(tile)
```

### Coût pairwise

Si deux tuiles en recouvrement sont conservées simultanément, utiliser un coût infini pour garantir une solution sans chevauchement.

Si les tuiles ne sont pas conservées simultanément, leur coût sera nul.

### Énergie réellement minimisée

À chaque stitching, vérifier :

```text
energy =
    gap_area +
    wg * sum(gradient_magnitude(tile))
```

Pour éviter un grand espace commun qui masquerait l'amélioration locale, accepter une nouvelle solution uniquement si l'énergie totale diminue après stitching.

## Phase 6 : rendu final

Calculer la couleur de chaque tuile comme la moyenne des couleurs des pixels de l'image source qu'elle couvre.

Rendu :

1. Initialiser l'image finale avec une couleur de fond.
2. Peindre les tuiles dans l'ordre déterminé par le résultat.
3. Conserver les trous non recouverts visibles.
4. Optionnellement, dessiner un joint ou un contour léger autour des tuiles.

Ne pas ajouter de contours sombres par défaut : ils appartiennent au rendu futur, pas à la spécification principale du papier.

## Phase 7 : API Python

Créer une interface Python semblable à :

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

Le module devra accepter :

- tableaux NumPy RGB ;
- chemins de fichiers ;
- objets OpenCV ;
- graines aléatoires ;
- nombre de couches ;
- nombre d'itérations ;
- taille de tuile.

CLI cible :

```bash
python -m mosaiccut \
  --input image.jpg \
  --output mosaic.png \
  --tile-size 30 \
  --orientations 32 \
  --layers 100 \
  --iterations 200
```

## Phase 8 : liaison Python/C++

Utiliser pybind11 pour exposer :

- `compute_orientation_field(...)` ;
- `generate_mosaic_layers(...)` ;
- `stitch_mosaic_layers(...)` ;
- `render_mosaic(...)` ;
- `validate_mosaic(...)`.

Les types de retour principaux devront être des tableaux NumPy :

- champ d'orientation ;
- masque de visibilité ;
- positions des tuiles ;
- orientations des tuiles ;
- image finale.

Les objets NumPy devront utiliser une convention de mémoire continue ou être convertis explicitement à la frontière.

## Phase 9 : métriques et validation

Mesurer :

- énergie totale ;
- pourcentage de pixels couverts ;
- aire totale des tuiles ;
- aire moyenne des intersections ;
- somme des gradients recouverte ;
- nombre de tuiles ;
- nombre de couches utilisées ;
- temps par phase ;
- énergie avant/après chaque stitching.

Ajouter une validation finale qui vérifie :

- toutes les tuiles sont dans l'image ;
- aucune tuile ne se chevauche ;
- chaque tuile utilise une orientation valide ;
- aucune tuile ne contient des pixels hors de l'image ;
- chaque centre appartient à une tuile conservée.

## Phase 10 : tests

### Tests C++

- graphique GCO sur une grille connue ;
- mise à jour correcte du champ d'orientation ;
- coût pairwise infini en cas de recouvrement ;
- coupe minimale sur un cas à deux couches ;
- résultat sans recouvrement ;
- invariant des couches disjointes ;
- précision des tables intégrales.

### Tests Python

- image blanche uniforme ;
- bande verticale ;
- cercle sur fond uni ;
- bord circulaire ;
- image synthétique avec contours forts ;
- taille de tuile supérieure à l'image ;
- résultat reproductible avec une graine fixe.

## Phase 11 : benchmarks

Construire des benchmarks pour :

- coût des tables intégrales ;
- alpha-expansion ;
- génération d'une couche ;
- génération de toutes les couches ;
- construction du graphe BK ;
- max-flow ;
- nombre d'itérations de stitching ;
- rendu final.

Commencer avec des images synthétiques 256×256, puis passer à 512×512 et 1024×1024.

Les résultats devront être enregistrés sous forme de tableau avec :

- résolution ;
- taille de tuile ;
- nombre d'orientations ;
- nombre de couches ;
- nombre d'itérations ;
- temps total ;
- mémoire maximale ;
- énergie finale.

## Phase 12 : validation visuelle

Tester les propriétés suivantes :

- alignement des tuiles aux contours forts ;
- lissage global des orientations ;
- réduction des trous ;
- absence de recouvrement ;
- tolérance aux contours faibles ;
- comportement reproductible ;
- stabilité avec plusieurs graines.

Comparer les sorties avec :

- une orientation aléatoire ;
- une orientation constante ;
- la sortie avant stitching ;
- la sortie après stitching ;
- les illustrations du papier.

## Ordre d'exécution recommandé

1. Implémenter les tests de géométrie.
2. Implémenter les tables intégrales.
3. Implémenter les coûts d'orientation.
4. Implémenter l'intégration GCO.
5. Vérifier visuellement le champ d'orientation.
6. Implémenter les couches candidates.
7. Implémenter les graphes BK.
8. Implémenter la première version du stitching.
9. Ajouter la liaison pybind11.
10. Ajouter l'API Python et la CLI.
11. Exécuter les benchmarks.
12. Ajuster les paramètres et documenter les limites.

## Résultat livrable attendu

Un paquet Python capable de générer une mosaïque à partir d'une image avec :

- des tuiles carrées orientées ;
- une orientation globale lissée ;
- une absence totale de recouvrement ;
- un alignement aux contours significatifs ;
- une minimisation des espaces entre tuiles ;
- une exécution reproductible ;
- une implémentation C++ utilisée directement par Python ;
- des tests C++ et Python couvrant les invariants essentiels.
