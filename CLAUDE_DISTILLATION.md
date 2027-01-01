# Distillation pour Claude : construction de mosaïques classiques

## Objectif

Document de contexte destiné à Claude pour comprendre, expliquer ou réimplémenter les méthodes de construction de mosaïques classiques décrites dans les papiers présents dans `papers/`.

Le projet ne vise pas une représentation de photo-mosaïque classique : les petits éléments sont des tuiles géométriques régulières qui doivent reproduire les propriétés visuelles d'une mosaïque historique.

Les références principales sont :

- `papers/Generating classic mosaics with graph cuts.pdf`
- `papers/Simulating classic mosaics with graph cuts.pdf`

## Propriétés visuelles essentielles

Une bonne mosaïque doit satisfaire simultanément :

1. les tuiles doivent suivre les contours importants de l'image ;
2. les orientations voisines doivent varier progressivement ;
3. les tuiles ne doivent pas se chevaucher ;
4. l'image doit être couverte avec peu d'espaces ;
5. une tuile ne doit pas traverser un contour fort ;
6. le nombre de tuiles ne doit pas être fixé artificiellement.

Les mosaïques sont principalement composées de carrés. On discretise les orientations dans `[0, π/2)` parce qu'un carré possède une symétrie à 90 degrés.

## Modèle principal

Pour chaque pixel `p`, on veut choisir :

```text
(v_p, φ_p)
```

où :

- `v_p ∈ {0,1}` indique si une tuile est centrée en `p` ;
- `φ_p` est son orientation.

L'énergie principale est :

```text
E(v, φ) =
    Σ_p (1 - v_p)
  + Σ_p v_p · D_p(φ_p)
  + Σ_{p,q ∈ N} V_pq(v_p, v_q, φ_p, φ_q)
```

Le terme `(1-vp)` minimise les trous.

Le terme `Dp(φp)` mesure la qualité d'une tuile candidate.

Le terme `Vpq` impose lissement, voisinage et absence de recouvrement.

## Calcul des données

### Image

Les calculs de l'énergie doivent être faits avec des intensités dans `[0,1]` :

```text
I = image / 255
```

Le rendu conserve les couleurs de l'image originale dans `[0,255]`.

### Alignement aux contours

Pour une tuile orientée, tester quatre côtés.

Pour chaque côté `i` :

- `Ri` est une région intérieure à la tuile près du côté ;
- `Bi` est une région extérieure adjacente ;
- comparer les sommes moyennes ou les sommes moyennes pondérées des couleurs.

La formulation du papier est :

```text
D_align(p, φ) =
    we · max_i
    |Σ I(Ri) - Σ I(Bi)|
```

avec `we < 0`.

Une région intérieure forte contrastée avec sa région extérieure fait diminuer l'énergie.

Pour éviter les biais liés à la rasterisation, une implémentation peut calculer :

```text
mean(Ri) - mean(Bi)
```

puis multiplier par l'aire nominale `tSize²/2`.

Une épaisseur de `tSize/2` pour `Bi` donne approximativement la même aire nominale que `Ri`.

### Évitement des contours

Le gradient doit être une grandeur Sobel non normalisée sur des intensités `[0,1]` :

```text
g = Sobel(I)
```

Le terme est :

```text
D_avoid(p, φ) =
    wv · Σ_{q ∈ T(p,φ)} |g(q)|
```

avec `wv > 0`.

Pour une tuile, une approximation nominale est :

```text
D_avoid =
    wv · mean(g dans la tuile) · tSize²
```

Ce terme pénalise une tuile qui traverse un contour.

### Coûts pairwise

Pour les orientations :

```text
|φp - φq|_(π/2)
    = min(|φp - φq|, π/2 - |φp - φq|)
```

Le terme pairwise vaut :

```text
0
    si vp == 0 ou vq == 0

ws · |φp - φq|_(π/2)
    si vp == vq == 1 et les tuiles ne se chevauchent pas

∞
    si vp == vq == 1 et les tuiles se chevauchent
```

La hauteur du voisinage du papier est :

```text
dist(p, q) <= √2 · tSize
```

Le voisinage doit être un voisinage géométrique, pas seulement les pixels 4-voisins.

## Étape 1 : champ d'orientation

### Entrée

- image RGB ;
- taille de tuile `tSize` ;
- nombre d'orientations, recommandé : 32 ;
- poids :
  - `we = -50`
  - `wv = 20`
  - `ws = 20`.

### Sortie

Une matrice `φ*[y,x]` contenant un label d'orientation par pixel.

### Énergie

```text
Eo(φ) =
    Σ_p Dp(φp)
  + Σ_{p,q∈N} ws·|φp-φq|_(π/2)
```

Elle est optimisée avec alpha-expansion.

### Intérêt

Cette étape conserve une orientation globale lisse tout en alignant les tuiles aux contours forts.

Elle ne décide pas encore quelles positions finales contiennent réellement une tuile.

## Étape 2 : génération des couches candidates

Une première stratégie fidèle au papier est régionnée.

### Règle importante

Les candidats sont tous les pixels de l'image.

Chaque pixel peut être centre de tuile dans plusieurs couches. Les couches ne doivent pas être obligatoirement disjointes.

### Construction d'une couche

1. choisir un pixel de départ `s` parmi les pixels qui ne sont pas encore centres dans une couche ;
2. trier tous les pixels par distance au carré à `s` ;
3. parcourir cette liste ;
4. placer une tuile candidate si elle ne chevauche pas une tuile déjà placée ;
5. retirer les pixels couverts par la tuile nouvellement placée de la liste courante ;
6. continuer jusqu'à épuisement des candidats.

La distance doit être utilisée sur toutes les positions :

```text
distance²(p,s) = (xp-xs)² + (yp-ys)²
```

### Critère d'arrêt

Créer des couches jusqu'à ce que tous les pixels aient été centre d'au moins une tuile dans au moins une couche.

Une limite `max_layers` peut exister comme garde-fou, mais elle ne doit pas remplacer le critère de couverture.

## Étape 3 : stitching des couches

Le stitching combine une couche courante `Pc` et une nouvelle couche `Pi`.

### Variables de changement

Pour une tuile appartenant à `Pc` :

```text
tp = vp
```

Pour une tuile appartenant à `Pi` :

```text
tq = 1 - vq
```

Les labels binaires sont ainsi définis.

### Coûts unaires

Pour `p ∈ Pc` :

```text
t_p = 0 : retirer la tuile, coût = gap_weight
t_p = 1 : garder la tuile, coût = D_p(φ*_p)
```

Pour `q ∈ Pi` :

```text
t_q = 0 : garder la tuile, coût = D_q(φ*_q)
t_q = 1 : retirer la tuile, coût = gap_weight
```

Pour éviter que une tuile garde un recouvrement, les coûts pairwise doivent devenir asymétriques.

### Coût pairwise du stitching

Le coût est appliqué uniquement si :

```text
x_p = 1  # tuile Pc gardée
x_q = 0  # tuile Pi gardée
```

avec l'arête orientée `(q,p)`.

Si les tuiles se chevauchent :

```text
poids = OVERLAP_PENALTY
```

avec une pénalité finie très supérieure à tous les autres coûts du graphe.

Si elles ne se chevauchent pas :

```text
poids = ws · |φp - φq|_(π/2)
```

### Décodage

- une tuile de `Pc` est gardée si `x_p == 1` ;
- une tuile de `Pi` est gardée si `x_q == 0`.

Après la coupe, vérifier qu'aucune tuile gardée ne se chevauche. Aucun décodage glouton ne doit remplacer la coupe.

### Acceptation

Initialiser une solution courante `vc` avec une couche tirée au hasard.

Pour chaque couche candidate :

1. calculer `ṽ = stitching(vc, couche)` ;
2. calculer `mosaic_energy(ṽ)` ;
3. accepter seulement si :

```text
mosaic_energy(ṽ) < mosaic_energy(vc)
```

Arrêter après une passe complète sans amélioration ou après `max_iterations`.

## Énergie exacte du stitching

L'énergie acceptée doit rester proche de :

```text
Ev(v) =
    Σ_tuiles(D_p(φ_p) - gap_weight)
  + Σ_{paires présentes} V_pq
```

à une constante près.

Elle vaut `infini` si deux tuiles présentes se chevauchent.

## Variante simplifiée : génération par colonnes

Une variante plus simple peut remplacer les couches aléatoires par des colonnes ou bandes de placement.

Cette variante doit encore assurer :

- candidats couvrant tous les pixels ;
- aucune tuile intérieure superposée ;
- une densité élevée ;
- recouvrement géré globalement ;
- acceptation par une énergie.

Elle ne doit pas être présentée comme la méthode exacte du papier si elle diverge du §6.2.1.

## Architecture recommandée

Python doit posséder :

- chargement des images ;
- calcul du gradient ;
- rasterisation des tuiles ;
- construction des régions `R/B` ;
- génération des couches ;
- calcul des coûts ;
- découpage et rendu ;
- GIF/vidéo des états intermédiaires ;
- tests.

C/C++ ne doit contenir que les solveurs natifs :

- GCO / GCoptimization pour alpha-expansion ;
- BK / max-flow pour les graphes binaires ;
- nanobind pour les bindings.

C++ ne doit pas lire d'image ni connaître la géométrie des tuiles.

## Principes numériques

- intensités RGB dans `[0,1]` ;
- poids GCO comme entiers après mise à l'échelle ;
- échelle fixe de 100 pour les coûts si GCO utilise les entiers ;
- vérifier que `100 × max(|coût|) < 1e9` ;
- utiliser des coûts pairwise angulaires métriques ;
- vérifier toutes les sous-unités avant le rendu.

## Invariants obligatoires

Tout test final doit vérifier :

1. aucune tuile ne se chevauche ;
2. aucune tuile ne dépasse de l'image ;
3. chaque tuile utilise une orientation valide ;
4. les couches sans chevauchement interne restent valides ;
5. tous les pixels sont centres au moins une fois dans l'ensemble des couches ;
6. l'énergie acceptée ne fait que diminuer ;
7. une graine produit toujours le même résultat ;
8. les coûts unaires ont les mêmes unités ;
9. les contours sont évités ;
10. les orientations varient progressivement.

## Pièges à éviter

- ne pas utiliser une grille fixe de pas `tSize` pour les candidats ;
- ne pas rendre les couches mutuellement disjointes ;
- ne pas mélanger les candidats au hasard sans tri par distance ;
- ne pas normaliser le gradient avec une méthode différente du papier ;
- ne pas confondre une pénalité diff de Potts avec la pénalité « les deux gardées » ;
- ne pas accepter une mosaïque qui augmente l'énergie ;
- ne pas supprimer le test de chevauchement après la coupe ;
- ne pas mettre les coûts pairwise angulaires à une échelle qui casse la métrique ;
- ne pas utiliser `gap_weight=1` sans mesurer son effet sur les sommes du papier.

## Tests synthétiques minimaux

- bande verticale noir/blanc ;
- bande horizontale noir/blanc ;
- disque sur fond uniforme ;
- bruit aléatoire lissé ;
- tuile hors bord ;
- grille uniforme ;
- chemin angulaire 0→90 degrés ;
- deux tuiles qui se chevauchent ;
- deux tuiles isolées ;
- cas `Dq < gap_weight` ;
- cas `Dq > gap_weight`.

## Résultat attendu

La reconstruction finale doit produire :

- une image RGB rendue ;
- un champ d'orientation ;
- la liste des tuiles gardées ;
- leurs orientations ;
- leur aire de couverture ;
- l'énergie finale ;
- une éventuelle séquence GIF des étapes alpha-expansion ;
- une éventuelle séquence GIF du stitching.
