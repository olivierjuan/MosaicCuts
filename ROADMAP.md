# Plan d'implémentation - mosaïques classiques avec graph cuts

## Objectif

Réimplémenter en Python l'algorithme décrit dans *Generating Classic Mosaics with Graph Cuts* (Computer Graphics Forum, 2010). Python gère intégralement les images, les gradients, la géométrie, les coûts, les couches et le rendu. C/C++ est uniquement utilisé pour les bibliothèques officielles d'alpha-expansion et de coupe maximale, exposées à Python par nanobind.

Le papier précédent *Simulating Classic Mosaics with Graph Cuts* servira de référence pour la génération des couches candidates et leur assemblage.

## Décisions de conception retenues

- **Périmètre initial** : reproduction fidèle du papier de 2010, pas une redéfinition artistique de l'algorithme.
- **Énergie** : formulation directe du papier principal. La génération de couches du papier précédent sera uniquement conservée comme éventuelle variante ultérieure.
- **Précision numérique** : privilégier des doubles lorsque GCO et BK le permettent. Si une bibliothèque impose des entiers, utiliser une mise à l'échelle entière commune documentée dans les paramètres.
- **Partage des responsabilités** : Python possède toutes les données de l'algorithme, calcule l'énergie et réalise le rendu. C++ ne reçoit que des graphes, des coûts et les données nécessaires à chaque coupe.
- **Livrable initial** : bibliothèque Python locale installable en développement + CLI, sans priorité sur la publication d'une wheel dans un premier temps.
- **Plateformes initiales** : macOS Apple Silicon et Linux.
- **Licences** : vérifier les licences GCO/BK avant toute intégration distribuable. Les dépendances ne seront pas regroupées dans le dépôt tant que leur statut n'est pas confirmé.
- **Déterminisme** : toutes les étapes aléatoires prennent une graine explicite ; l'ordre des itérations et des nœuds doit être stable.

## Choix ouverts restant à trancher pendant l'implémentation

Les décisions suivantes pourront être testées avec des images synthétiques sans modifier l'architecture :

- convention exacte pour les pixels situés sur une frontière de tuile ;
- centres à coordonnées entières ou centres pouvant être sous-pixel ;
- nombre et ordre des étapes d'optimisation des orientations et de la visibilité ;
- degré de voisinage pour les coûts pairwise ;
- stratégie finale pour un très grand nombre de variables ;
- normalisation exacte des coûts doubles vers les entiers si nécessaire ;
- traitement des tuiles dont le centre ou une partie dépasse de l'image.

## Bibliothèque de graph cuts

Utiliser les bibliothèques officielles suivantes :

- **GCO / GCoptimization** pour l'optimisation multi-label par alpha-expansion ;
- **BK MaxFlow** pour les graphes binaires utilisés lors du stitching.

Le cœur C++ ne contient aucune logique de mosaïque ni aucune opération sur les images. Il fournit uniquement :

1. une fonction d'alpha-expansion multi-label ;
2. une fonction de coupe minimale binaire ;
3. les bindings nanobind correspondants.

Architecture prévue :

```text
Python
  ├── entrée/sortie images
  ├── configuration
  ├── visualisation
  └── métriques

nanobind
  │
C++ MosaicCore
  ├── GCoptimization
  ├── BK MaxFlow
  └── bindings nanobind
```

## Structure du dépôt

```text
MosaicCuts/
├── CMakeLists.txt
├── pyproject.toml
├── README.md
├── ROADMAP.md
├── native/
│   ├── CMakeLists.txt
│   ├── alpha_expansion.cpp
│   ├── maxflow.cpp
│   └── bindings.cpp
├── mosaiccuts/
│   ├── __init__.py
│   ├── cli.py
│   ├── image.py
│   ├── tiles.py
│   ├── orientation.py
│   ├── layers.py
│   └── stitching.py
├── tests/
│   ├── cpp/
│   └── python/
└── samples/
```

Dépendances prévues :

- C++17 ;
- CMake ;
- nanobind ;
- NumPy pour les tableaux échangés ;
- Pillow pour le chargement des fichiers ;
- SciPy pour Sobel et les opérations spatiales ;
- Numba comme accélérateur optionnel des boucles géométriques ;
- GCO-v3 pour l'alpha-expansion ;
- BK MaxFlow pour les sous-graphes binaires ;
- scikit-build-core pour la construction locale de l'extension ;
- Tyro pour la configuration CLI typée ;
- Rich pour les barres de progression, tableaux et diagnostics.

Versions et licences des bibliothèques natives seront épinglées avant l'ajout des sources dans l'arborescence.

## Phase 1 : fondations Python

### Structures principales

Définir en Python les structures de données suivantes :

```cpp
@dataclass(frozen=True)
class Tile:
    center_x: int
    center_y: int
    orientation: int
    average_colour: tuple[float, float, float]
```

Définir une grille NumPy `orientation_field` pour conserver les labels d'orientation.

### Géométrie des tuiles

Toutes les tuiles seront carrées et auront initialement la même taille.

Convention à déterminer puis figer par des tests :

- les coordonnées des centres sont des coordonnées entières de pixels ;
- les tuiles sont rasterisées dans les pixels dont le centre tombe à l'intérieur du carré tourné ;
- les pixels de l'image sont inclus sans débordement ;
- la taille impaire utilisera le centre exact du pixel ;
- la taille paire utilisera une demi-pixellisation explicite ;
- les bords partagés entre deux tuiles devront suivre la même règle dans tous les coûts.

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

Python construit les tableaux numériques suivants :

- matrice unaire `unary[pixel, label]` ;
- matrice des labels voisins ;
- fonction ou matrice pairwise décrivant la distance modulaire ;
- masque des couples de pixels faisant partie du voisinage.

GCoptimization est appelé via nanobind avec ces données. C++ ne reçoit ni l'image, ni les tuiles, ni les régions de couleur.

L'interface Python/C++ minimale sera :

```python
labels = native.alpha_expansion(
    unary=unary,
    pairwise=pairwise,
    neighborhood=neighbors,
)
```

L'optimisation initiale utilisera alpha-expansion sur le champ d'orientation.

Pour la formulation directe du papier principal, ajouter aux itérations les variables binaires de visibilité et les variables d'orientation, ou optimiser ces ensembles de variables séparément si l'expérience confirme que c'est nécessaire. Les termes développés en Python seront :

```text
E(v, φ) =
    sum((1 - vp) pour chaque pixel) +
    sum(vp * Dp(φp)) +
    sum(Vpq(vp, vq, φp, φq))
```

Le premier terme minimise les trous, le second représente alignement et évitement, et le troisième impose la régularité des orientations et interdit les chevauchements.

Paramètres initiaux issus du papier :

```text
n_orientations = 32
tile_size      = 30
we             = -50
wv             = 20
ws             = 20
```

Ces valeurs devront être configurables et vérifiées sur plusieurs images.

## Phase 4 : couches candidates - variante optionnelle

Cette phase n'est pas requise par la formulation directe du papier principal. Elle reste une piste issue du papier précédent, à réviser uniquement après l'obtention d'un premier pipeline fidèle.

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

Bord de l'image : aucun des deux papiers ne le traite. Un centre n'est candidat que si au moins `min_tile_visibility` (défaut `0.5`) de l'aire de sa tuile tombe dans l'image ; `0` accepte toute tuile rognée, `1` seulement les tuiles entièrement intérieures. L'union des couches couvre exactement ces centres.

Pixel de départ : le papier 2010 (§6.2.1) tire `s` uniformément dans tous les pixels. Par défaut (`seed_from_uncovered=True`), `s` est tiré parmi les centres qu'aucune couche ne couvre encore, ce qui réduit le nombre de couches d'environ un quart ; `seed_from_uncovered=False` rétablit le tirage du papier.

## Phase 5 : stitching des couches - variante optionnelle

Cette phase utilise l'approche du papier précédent (2007, Table 1, éqs. 9-12). Elle est disponible via `stitching="2007"` ; le défaut `stitching="2010"` reste les éqs. 15/16. La boucle d'acceptation est commune aux deux variantes.

Commencer avec une couche aléatoire comme solution courante `M_current`.

Pour chaque itération :

1. Choisir une autre couche aléatoirement.
2. Python construit le sous-ensemble des tuiles qui se chevauchent avec la solution courante.
3. Python prépare les coûts binaires unaires et pairwise.
4. BK MaxFlow est appelé via nanobind pour couper le graphe.
5. Python convertit la coupe en masque de visibilité.
6. Conserver la nouvelle solution uniquement si elle améliore l'énergie globale calculée en Python.

Arrêt (2010 §6.2.2) : quand un passage complet sur les couches n'apporte aucune amélioration. `max_iterations` (défaut `None`, sans limite) borne en plus le nombre de stitchings.

Interface Python/C++ minimale :

```python
labels = native.binary_stitch(
    unary_source=source_cost,
    unary_sink=sink_cost,
    pairwise=pairwise,
)
```

Le label doit avoir une signification inversée selon la couche d'origine :

- dans `M_current`, `0` conserve la tuile ;
- dans la nouvelle couche, `1` conserve la tuile.

### Coût unaire

```text
D_s(conservée) = wg * sum_{p in T_s} |g(p)|
D_s(retirée)   = A_s   (pixels de l'image couverts par s seule)
```

`wg = 0.015` (`edge_weight`). `|g|` est le gradient de Sobel des intensités dans `[0, 1]`, le même que `D_avoid` ; le papier ne fixe pas cette échelle.

### Coût pairwise

Pour `s` dans `M_current` et `r` dans la nouvelle couche qui se chevauchent :

- les deux conservées : coût infini (aucun chevauchement) ;
- les deux retirées : `O_sr`, l'aire de leur intersection dans l'image ;
- une seule conservée : `0`.

Aucune arête entre tuiles disjointes : le stitching 2007 n'a pas de terme de lissage.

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
from mosaiccuts import MosaicCuts

result = MosaicCuts(
    tile_size=30,
    orientations=32,
    alignment_weight=-50,
    avoidance_weight=20,
    smoothness_weight=20,
    gap_weight=1.0,  # coefficient littéral des éqs. 4/15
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

### Interface Tyro

La CLI sera construite avec Tyro à partir d'une dataclass ou d'une structure Pydantic. Les annotations Python fourniront les types, les valeurs par défaut, les aides et les conversions.

Structure de configuration envisagée :

```python
from dataclasses import dataclass
from pathlib import Path

import tyro


@dataclass
class MosaicCutsConfig:
    input: Path
    output: Path = Path("mosaic.png")
    tile_size: int = 30
    orientations: int = 32
    alignment_weight: float = -50.0
    avoidance_weight: float = 20.0
    smoothness_weight: float = 20.0
    seed: int | None = None


def main() -> None:
    config = tyro.cli(MosaicCutsConfig)
    run(config)
```

Tyro sera utilisé comme seul générateur d'arguments. Les options de couches et d'itérations seront ajoutées pour les variantes ultérieures.

### Interface Rich

Rich affichera :

- une barre de progression par étape ;
- le temps écoulé ;
- les paramètres retenus ;
- les métriques finales ;
- les erreurs et chemins de sortie ;
- un tableau récapitulatif des dimensions, tuiles et couverture.

Rich restera optionnel pour les usages scriptés. En mode JSON ou CI, les sorties structurées seront privilégiées et les styles Rich désactivés.

CLI cible :

```bash
python -m mosaiccuts --input image.jpg --output mosaic.png
```

## Phase 8 : liaison Python/C++

Utiliser nanobind pour exposer :

- `alpha_expansion(unary, pairwise, neighborhood)` ;
- `binary_stitch(unary_source, unary_sink, pairwise)` ;
- éventuellement `maxflow(...)` pour les variantes binaires.

Les types de retour principaux devront être des tableaux NumPy :

- champ d'orientation ;
- masque de visibilité ;
- positions des tuiles ;
- orientations des tuiles ;
- image finale.

Les objets NumPy devront utiliser une convention de mémoire continue ou être convertis explicitement à la frontière.

La construction locale devra exposer une extension importable sous `mosaiccuts._native`. Le module Python et la CLI devront rester utilisables sans importer directement les types C++.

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
- alpha-expansion sur trois labels ;
- coût pairwise avec symétrie d'angle ;
- coupe minimale sur une forêt connue ;
- conservation des capacités binaires ;
- transmission correcte des tableaux NumPy contigus ;
- absence de copie inutile dans les petits graphes ;
- comportement reproductible entre deux appels.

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

1. Définir les structures Python `Tile` et `OrientationField`.
2. Implémenter les tables intégrales.
3. Implémenter la rasterisation des tuiles et les tests de géométrie.
4. Implémenter les coûts d'orientation.
5. Construire l'extension native minimale avec nanobind.
6. Ajouter l'intégration GCO avec alpha-expansion.
7. Vérifier visuellement le champ d'orientation.
8. Implémenter les variables de visibilité et la validation sans chevauchement.
9. Ajouter l'optimisation finale fidèle à l'énergie du papier.
10. Ajouter l'API Python et la CLI.
11. Comparer les sorties avant et après chaque optimisation.
12. Exécuter les benchmarks sur macOS Apple Silicon et Linux.
13. Ajuster les paramètres et documenter les limites.
14. N'aborder les couches candidates et le stitching que comme une variante après le jalon fidèle.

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

## État d'avancement

- [x] dépôt Python/C++ initial ;
- [x] dépendances locales configurées ;
- [x] sources GCO et BK intégrées dans `native/vendor` ;
- [x] extension nanobind construite ;
- [x] alpha-expansion accessible depuis Python ;
- [x] callback Python sur les passes alpha-expansion avec énergie GCO ;
- [x] coupe binaire BK accessible depuis Python ;
- [x] chargement RGB et gradients Python ;
- [x] rasterisation des tuiles en Python ;
- [x] champ d'orientation via alpha-expansion ;
- [x] coûts exacts R/B accélérés par Numba ;
- [x] packing initial sans chevauchement ;
- [x] génération de couches candidates (non disjointes avec `stitching="2010"`, par défaut ; disjointes avec `stitching="2007"`, alias `variant`) ;
- [x] variante 2007 du packing (couches disjointes, stitching A_s / O_sr, acceptation sur l'éq. 12) ;
- [x] stitching initial des couches via BK ;
- [x] validation des intersections finales ;
- [x] CLI Tyro/Rich ;
- [x] tests natifs, géométriques, couches et stitching ;
- [x] tables intégrales rotatives pour les régions R1-R4/B1-B4 ;
- [x] benchmark reproductible mono-résolution ;
- [x] benchmark multi-résolution reproductible ;
- [x] workflow CI macOS/Linux ;
- [x] capture des solutions après chaque alpha-expansion ;
- [x] export GIF des champs d’orientation successifs ;
- [x] nettoyage du mode direct conforme à la revue ;
- [x] coûts D_align/D_avoid remis aux sommes du papier sur intensités [0,1] ;
- [ ] tables D_avoid rotatives validées à 5 % ;
- [ ] résultats comparatifs exécutés sur les deux plateformes ;
- [x] packaging local wheel/sdist ;
- [ ] versionnage de distributions publiables.
