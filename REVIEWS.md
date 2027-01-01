# Revue de l'implémentation : « Generating Classic Mosaics with Graph Cuts » (Liu, Veksler, Juan, 2010)

Document destiné à un agent d'implémentation (Claude Haiku). Il décrit les écarts entre le code
et le papier `papers/Generating classic mosaics with graph cuts.pdf`, puis donne des tâches
ordonnées, avec des critères d'acceptation vérifiables.

## Règles pour l'agent

- Traiter les tâches **dans l'ordre**. Une tâche = un commit. Lancer `pytest` avant chaque commit ;
  ne jamais committer avec des tests rouges.
- Ne pas modifier `native/vendor/`. Les seules modifications C++ autorisées sont dans `native/bindings.cpp`.
- Après toute modification de `native/bindings.cpp`, recompiler l'extension (`uv pip install -e .`
  ou la commande de build du projet) avant de lancer les tests.
- Garder les valeurs par défaut du papier : `n = 32` orientations, `we = -50`, `wv = 20`. Exception :
  avec un voisinage dense ou remis à l'échelle (`paper`, `ring`, `grid`), `ws = 1` (et non 20), voir T11 ;
  le défaut `grid4` garde `ws = 20` (voir « Fusion des deux branches `main` » en fin de document).
- Si une tâche impose un choix non décrit ici, **ne pas inventer** : s'arrêter et le signaler.
- Chaque correction s'accompagne d'au moins un test unitaire dans `tests/`.

## État des tâches

Dernière vérification : 2026-12-21, sur le commit `85af28c` (45 tests verts).

| Tâche | Objet | État |
|---|---|---|
| T1 | Arêtes orientées dans `binary_cut` | ✅ Réalisée |
| T2 | Normalisation par la moyenne | ⚠️ Réalisée, puis **annulée par T2bis** : c'était un écart au papier |
| **T2bis** | **Retour aux sommes des éq. 6–7, intensités dans [0,1]** | ⬜ **Ouverte, à faire en premier** |
| T3 | Énergie exacte `mosaic_energy` | ✅ Réalisée |
| T4 | Stitching selon les éq. 13–16 | ✅ Réalisée |
| T5 | Boucle de stitching avec acceptation | ✅ Réalisée, avec les corrections de relecture |
| T6 | Couches candidates du §6.2.1 | ✅ Réalisée |
| T7.1 | Voisinage vectorisé | ✅ Réalisée |
| T7.2 | Summed-area tables pour D_avoid | ⬜ Ouverte (après T2bis) |
| T7.3 | Second calcul des coûts dans `visibility.py` | ✅ Sans objet (module supprimé) |
| T8 | Nettoyage, couleur de joint, suppression du mode `direct` | ✅ Réalisée. Le mode `direct` a été supprimé **sans accord** de l'utilisateur, qui doit encore confirmer |
| Nettoyage | Ligne morte `unary = np.empty`, variable `iterations` inutilisée | ⬜ Ouverte |
| T9 | Voisinage creux en anneau pour l'orientation | ✅ Réalisée |
| T10 | Variante 2007 (couches disjointes, stitching A_s / O_sr) | ✅ Réalisée par Claude (Opus), 63 tests verts. `wg` reste à choisir |
| T11 | Orientation : lissage qui écrasait les données, régions B tronquées, voisinage `"grid"` | ✅ Réalisée par Claude |

Ordre conseillé pour les tâches ouvertes : **T7.2 → nettoyage**.

Note : T2bis a un commit (`2ef870c`), mais il n'a pas encore été revérifié en relecture.

## Rappel du papier (formules de référence)

Énergie complète (éq. 4), sur des variables par pixel `(v_p ∈ {0,1}, φ_p)` :

```
E(v, φ) = Σ_p (1 − v_p) + Σ_p v_p · D_p(φ_p) + Σ_{p,q ∈ N} V_pq(v_p, v_q, φ_p, φ_q)
```

- `D_p(φ) = D_align + D_avoid` (éq. 5).
- `D_align = we · max_{i=1..4} ‖ ΣI(R_i) − ΣI(B_i) ‖` (éq. 6), avec `we < 0`.
- `D_avoid = wv · Σ_{q ∈ T(p,φ)} ‖g(q)‖` (éq. 7), où g est le gradient de Sobel et `wv > 0`.
- Voisinage : `N = {(p,q) : dist(p,q) ≤ √2 · tSize}`.
- `V_pq` (éq. 8) vaut :
  - 0 si `v_p = 0` ou `v_q = 0` ;
  - `ws · |φp − φq|_(π/2)` si les deux tuiles sont présentes et ne se chevauchent pas ;
  - ∞ si les deux tuiles sont présentes et se chevauchent.
- `|a − b|_(π/2) = min(|a − b|, π/2 − |a − b|)` (éq. 9).

Étape 1 (§6.1) : on minimise `Eo(φ) = Σ D_p(φ_p) + Σ_N ws·|φp−φq|_(π/2)` par alpha-expansion (GCO).

Étape 2a (§6.2.1), couches candidates. Pour chaque couche :
1. choisir au hasard un pixel de départ `s` ;
2. trier **tous les pixels** par distance croissante à `s` ;
3. parcourir cette liste et ajouter la tuile centrée en `q` si elle ne chevauche aucune tuile déjà
   placée, puis retirer de la liste tous les pixels de `T(q, φ*_q)`.

On crée des couches jusqu'à ce que **chaque pixel soit centre d'une tuile dans au moins une couche**.
Les couches n'ont pas besoin d'être disjointes.

Étape 2b (§6.2.2), stitching. `vc` est initialisé avec une couche choisie au hasard. Ensuite, on
répète : choisir une couche `vi` au hasard, calculer la coupe optimale de `Ẽv` (éq. 13), et accepter
le résultat seulement si `Ev(ṽ) < Ev(vc)` (éq. 12, énergie exacte). On s'arrête quand aucune couche
n'améliore `vc`, ou au nombre maximal d'itérations.

Changement de variable (éq. 14–16) :
- `t_p = v_p` si `p ∈ Pc` ;
- `t_q = 1 − v_q` si `q ∈ Pi`.

Coûts dans les nouvelles variables :
- `D'_p` (p ∈ Pc) : `t_p = 0 → 1` et `t_p = 1 → D_p`.
- `D'_q` (q ∈ Pi) : `t_q = 0 → D_q` (tuile gardée) et `t_q = 1 → 1` (tuile retirée).
- `V'_pq` vaut `V_pq(1,1)` **uniquement** quand `t_p = 1, t_q = 0` (les deux tuiles sont gardées).
  Il vaut 0 dans les trois autres cas.

Le terme est donc **asymétrique** : c'est une arête orientée dans le graphe.

---

## Constats

Les constats sont classés du plus grave au moins grave.

### C1 — Le graph cut du stitching n'empêche pas le chevauchement (bug, vérifié)

Fichiers : `native/bindings.cpp:320`, `mosaiccuts/stitching.py:85-110`, `mosaiccuts/visibility.py:95-120`.

`binary_cut` appelle `graph.add_edge(a, b, w, w)`. C'est une pénalité de Potts : elle coûte `w`
quand les labels de `a` et `b` sont **différents**. Pour deux tuiles qui se chevauchent, il faut au
contraire pénaliser le cas « les deux gardées ». Ce coût n'est pas sous-modulaire dans les variables
`v`, et c'est précisément ce que règle le changement de variable `t` du papier. Il n'est pas implémenté.

Vérification exécutée :

```python
_native.binary_cut(np.array([-3.,5.]), np.array([1.,1.]), np.array([[0,1]],dtype=np.int32), np.array([1e12]))
# -> [0 0] : les deux tuiles qui se chevauchent sont gardées (label 0 = garder)
```

Conséquence : la coupe garde presque tout. Les chevauchements sont ensuite retirés par la boucle
gloutonne `if np.any(occupied[py, px]): continue`. Le « stitching » se réduit donc à « garder la
mosaïque courante, puis ajouter les tuiles entrantes qui ne la touchent pas ».

Sémantique de `binary_cut`, à connaître :
- label 0 = segment SOURCE, qui paie `cost0` ;
- label 1 = segment SINK, qui paie `cost1` ;
- `add_edge(a, b, cap, rev_cap)` : `cap` est payé quand `a` est en SOURCE et `b` en SINK ;
  `rev_cap` est payé dans le cas inverse.

### C2 — Coûts unaires du stitching inversés, et différents du papier (bug)

Fichier : `mosaiccuts/stitching.py:63-64`.

Le code utilise `cost_keep = 0` et `cost_remove = aire + 0.015 · Σ‖g‖`. Retirer une tuile posée sur
un contour coûte donc plus cher, ce qui encourage les tuiles qui floutent les contours. C'est le
contraire de `D_avoid`. Le papier demande : garder coûte `D_p(φ*_p)`, retirer coûte `1`.

### C3 — Éléments du stitching absents

Fichiers : `mosaiccuts/stitching.py`, `mosaiccuts/pipeline.py:296-309`.

- Le terme de lissage `ws·|φp−φq|_(π/2)` entre une tuile de Pc et une tuile de Pi, voisines et sans
  chevauchement, est absent.
- Le test d'acceptation `Ev(ṽ) < Ev(vc)`, calculé avec l'énergie exacte (éq. 12), est absent.
- La boucle d'arrêt (« aucune couche n'améliore ») est absente : le code fait un seul passage.
- Le voisinage n'est pas celui du papier : le code relie les paires dont les boîtes englobantes se
  recoupent, au lieu de `dist ≤ √2·tSize`.
- Le pixel-poids de chevauchement est fini (`float(overlap)`). Le papier demande ∞.

### C4 — Génération des couches non conforme

Fichier : `mosaiccuts/layers.py`.

- Les centres candidats sont sur une **grille de pas `tile_size`** (l. 26-30) au lieu de tous les
  pixels. Deux carrés tournés à un pas de tSize se chevauchent toujours, donc le pavage reste lâche
  quoi qu'il arrive.
- L'ordre est un mélange aléatoire (l. 32, l. 65) au lieu d'un tri par distance au pixel de départ.
- Les couches sont forcées disjointes (ensemble `assigned`, l. 76/91/108). Elles se vident donc
  progressivement, puis le code bascule sur des couches à une seule tuile. Le papier ne demande pas
  cette disjonction.
- `pipeline.py:290` limite à `max_layers=32`. Le papier fixe comme critère d'arrêt la couverture de
  tous les pixels (dans la Figure 8, il assemble 64 puis 98 couches).

### C5 — Échelles incohérentes entre D_align et D_avoid (vérifié)

Fichier : `mosaiccuts/orientation.py:151, 168`, et `mosaiccuts/image.py:29`.

- `D_align` est une **moyenne** normalisée dans [0,1] (division par `255·√3`), puis multipliée par −50.
- `D_avoid` est une **somme brute** du gradient de `ndimage.sobel` (non normalisé, jusqu'à environ
  1440 par pixel) sur environ tSize² pixels, puis multipliée par 20.

Mesure sur un disque synthétique (tuile de 12) : selon l'angle, `D_align` varie de **14** et
`D_avoid` de **115 000**. L'alignement et le lissage (≤ 20·π/4 ≈ 15,7 par arête) ne pèsent donc
pratiquement rien.

Le même problème casserait le stitching une fois corrigé selon l'éq. 15 : le coût de retrait vaut 1,
donc avec `D_p ≈ 10⁵` aucune tuile ne serait jamais gardée.

> **Mise à jour.** La correction proposée en T2 (passer aux moyennes) était elle-même un écart au
> papier, qui écrit des **sommes** sans normalisation. La bonne correction est T2bis : garder les
> sommes, avec des intensités dans [0,1]. Voir la section « Suivi ».

### C6 — Performance

- `orientation.py:198` (`build_orientation_neighbors`) est écrit en boucles Python pures. Avec
  tSize = 30, cela donne environ 2 800 arêtes par pixel, soit environ 1,7·10⁹ arêtes pour une image
  de 867×691.
- `_compute_exact_costs_numba` fait une force brute en `O(pixels × 32 × 4 × (2r+1)²)`. Le papier
  utilise des summed-area tables. `RotatedIntegralTables` (`rotated_integrals.py`) existe mais n'est
  utilisé nulle part dans le pipeline.
- `scale_for_gco` (`bindings.cpp:14`) n'est pas utilisé. `cost_scale = 1.0` avec un arrondi à
  l'entier : c'est acceptable seulement si les coûts sont d'un ordre de grandeur ≥ 10.
- `visibility.py:55` recalcule tout le volume de coûts une seconde fois.

### C7 — Points mineurs

- `pipeline.py:249, 311` : le rendu part de `image.copy()`, donc les espaces vides montrent l'image
  d'origine. Il faudrait une couleur de joint uniforme (par exemple gris foncé) pour que les espaces
  restent visibles.
- `pipeline.py:282` recalcule `sobel_magnitude`. `pipeline.py:327` fait un aller-retour inutile
  label → angle → label.
- Les régions `B_i` ont une épaisseur de `tile_size/4` et des bornes inclusives : un pixel en
  `u = half` appartient à la fois à `R_1` et `B_1`. Le papier ne précise pas ce point ; il faut le
  documenter, sans forcément le changer.
- Le mode `packing_method="direct"` (`visibility.py`) n'existe pas dans le papier. Il a le même bug
  que C1 et utilise une grille de pas `2·tile_size`.

### Ce qui est conforme

- 32 orientations sur `[0, π/2)`.
- Distance modulo π/2 (éq. 9), dans `build_pairwise_costs`.
- Voisinage `√2·tSize` pour l'étape d'orientation.
- Alpha-expansion avec GCO, max-flow avec BK.
- Couleur de tuile = moyenne des pixels couverts.
- Géométrie des tuiles cohérente entre `tiles.py` et `orientation.py`
  (`u = dx·cos + dy·sin`, `v = dy·cos − dx·sin`).

---

## Tâches

### T1 — Arêtes orientées dans `binary_cut` (corrige C1, partie native) — ✅ réalisée

1. Dans `native/bindings.cpp`, ajouter à `binary_cut` un paramètre optionnel `reverse_weights`
   (ndarray double 1D, de même longueur que `edge_weights`). S'il est absent, garder le comportement
   actuel `rev = w`. Appeler `graph.add_edge(nodes[a], nodes[b], edge_weights[i], reverse_weights[i])`.
   Mettre à jour `NB_MODULE` (`nb::arg("reverse_weights") = nb::none()`, ou bien une nouvelle
   fonction `binary_cut_directed` si c'est plus simple avec nanobind).
2. Tests dans `tests/test_native.py` :
   - arête `(a, b, cap=10, rev=0)` avec `a : cost0=0, cost1=3` et `b : cost0=3, cost1=0`.
     La configuration préférée `(0, 1)` coûterait 10, donc la coupe doit choisir une autre
     configuration, de coût 3 (`(0, 0)` ou `(1, 1)`) ;
   - même graphe avec l'arête `(b, a, cap=10, rev=0)` : la coupe doit renvoyer `(0, 1)`, de coût 0 ;
   - un coût unaire négatif est bien pris en compte : un nœud avec `cost0 = -5`, `cost1 = 0` reçoit
     le label 0.

Critère d'acceptation : les anciens tests de `binary_cut` passent toujours.

### T2 — Normalisation cohérente du coût de données (corrige C5) — ⚠️ réalisée, annulée par T2bis

> Ne pas refaire cette tâche. Elle est conservée pour l'historique. Le passage aux moyennes
> s'écarte du papier, et T2bis le remplace. Seul le point « facteur d'échelle 100 pour GCO » reste
> valable.

1. Dans `image.py`, ajouter une fonction `normalized_gradient(rgb)` qui renvoie
   `sobel_magnitude(rgb) / (4·255·√2)`, valeur dans [0,1], et l'utiliser partout où D_avoid est calculé.
2. Dans `_compute_exact_costs_numba` et `compute_data_costs`, calculer D_avoid comme une **moyenne**
   sur la tuile (`gradient_sum / count`) au lieu d'une somme. D_align et D_avoid sont alors tous deux
   dans [0,1] avant pondération.
3. Documenter ce choix dans la docstring : le papier écrit des sommes, et la normalisation par la
   moyenne est un choix d'implémentation qui rend `we/wv/ws` comparables.
4. Ajouter un test sur l'image synthétique du disque (rayon 15, tuile 12, pixel près du bord) :
   l'amplitude de variation de D_align selon l'angle doit être du même ordre de grandeur que celle de
   D_avoid (rapport compris entre 0,01 et 100).

Attention : avec des coûts dans [−50, 20] et `cost_scale = 1`, l'arrondi entier pour GCO devient
grossier. Dans `bindings.cpp`, utiliser un facteur d'échelle fixe de 100, appliqué de la même manière
aux coûts unaires et aux coûts pairwise. Supprimer `scale_for_gco`, ou l'utiliser avec ce même
facteur pour tous les termes.

### T3 — Fonction d'énergie exacte de la mosaïque (prépare C3) — ✅ réalisée

Créer `mosaiccuts/energy.py` avec :

```python
def mosaic_energy(tiles, data_costs, tile_size, orientations, smoothness_weight, gap_weight=1.0) -> float
```

Elle doit calculer `Σ_{tuiles}(D_p(φ_p) − gap_weight) + Σ_{paires présentes, dist ≤ √2·tSize} V_pq`.
Cela équivaut à l'éq. 12 à une constante près (`|S|·gap_weight`). Le résultat vaut `inf` si deux
tuiles présentes se chevauchent.

Le test de chevauchement utilise les ensembles de pixels de `tile_pixels`. Optionnel : une table de
correspondance `(Δx, Δy, label_p, label_q) → chevauche ?`, comme dans le papier.

Tests :
- deux tuiles qui se chevauchent → `inf` ;
- deux tuiles éloignées de plus de `√2·tSize` → aucun terme pairwise ;
- deux tuiles voisines de labels 0 et 16 (sur 32) → le terme pairwise vaut `ws·π/4`.

### T4 — Réécriture du stitching selon les éq. 13–16 (corrige C1, C2, C3) — ✅ réalisée

Dans `mosaiccuts/stitching.py`, réécrire `stitch_mosaic_layers(current, incoming, data_costs, ...)` :

1. `Pc` = tuiles de `current`, `Pi` = tuiles de `incoming`. Une tuile présente dans les deux (même
   centre, donc même orientation φ*) est traitée **uniquement comme élément de Pc**.
2. Un nœud par tuile. Le label binaire `x` vaut `t` :
   - p ∈ Pc : `cost0 = gap_weight` (t=0, retirée), `cost1 = D_p` (t=1, gardée) ;
   - q ∈ Pi : `cost0 = D_q` (t=0, gardée), `cost1 = gap_weight` (t=1, retirée).
3. Pour chaque paire `p ∈ Pc`, `q ∈ Pi \ Pc` avec `dist(p,q) ≤ √2·tSize` :
   - si les tuiles se chevauchent : `w = OVERLAP_PENALTY`, une constante finie très supérieure à la
     somme des valeurs absolues de tous les coûts unaires et pairwise du graphe ;
   - sinon : `w = ws·|φp−φq|_(π/2)`.

   La pénalité doit s'appliquer quand `x_p = 1` (SINK) et `x_q = 0` (SOURCE). Avec la sémantique BK,
   cela correspond à l'appel `add_edge(q, p, cap=w, rev=0)`, soit l'arête `(q, p)` avec
   `edge_weights = w` et `reverse_weights = 0`.
4. Décodage :
   - p ∈ Pc est gardée si `x_p == 1` ;
   - q ∈ Pi est gardée si `x_q == 0`.
5. **Supprimer** la boucle gloutonne `if np.any(occupied...)` du décodage. Après la coupe, faire à la
   place une assertion qui vérifie l'absence de chevauchement : si la coupe est correcte, il n'y en
   a pas.
6. Tests dans `tests/test_stitching.py` :
   - deux tuiles qui se chevauchent, l'une dans Pc et l'autre dans Pi, ne sont jamais gardées toutes
     les deux ;
   - entre deux tuiles en conflit, on garde celle dont `D_p` est le plus bas ;
   - une tuile isolée de Pi avec `D_q < gap_weight` est ajoutée, et une tuile avec
     `D_q > gap_weight` n'est pas ajoutée ;
   - le résultat ne contient que des tuiles issues de `current ∪ incoming`.

### T5 — Boucle de stitching avec acceptation (corrige C3) — ✅ réalisée

Dans `pipeline.py::_pack` :

1. Calculer `gradient` et `data_costs` **une seule fois**, et les transmettre ; supprimer la ligne 282.
2. Initialiser `vc` avec une couche tirée au hasard (`rng` avec graine).
3. Boucler :
   - tirer une couche au hasard ;
   - calculer `ṽ = stitch(vc, couche)` ;
   - si `mosaic_energy(ṽ) < mosaic_energy(vc)`, faire `vc = ṽ`.

   Arrêter quand un passage complet sur toutes les couches (dans un ordre aléatoire) n'apporte
   aucune amélioration, ou à `max_iterations`. Ajouter ce paramètre au constructeur `MosaicCuts`,
   avec une valeur par défaut raisonnable, par exemple `10 × nb_couches`.
4. Test : l'énergie de `vc` est décroissante (au sens large) au fil des itérations, sur une petite
   image synthétique.

### T6 — Couches candidates conformes au §6.2.1 (corrige C4) — ✅ réalisée

Réécrire `generate_mosaic_layers` :

1. Les candidats sont **tous les pixels** `(x, y)`, chacun avec l'orientation `φ*[y, x]`.
2. Pour chaque couche :
   - tirer un pixel de départ `s` parmi les pixels **qui ne sont encore centre d'aucune couche**
     (cela garantit la couverture) ;
   - trier tous les pixels par distance à `s` (utiliser `np.argsort` sur les distances au carré) ;
   - parcourir la liste et placer une tuile si elle ne chevauche aucune tuile de la couche. Le test
     se fait par masque `occupied` ou par la table de correspondance ;
   - après chaque placement, marquer « à ignorer pour cette couche » les pixels de `T(q, φ*_q)`.
3. Arrêter quand tous les pixels ont été centre dans au moins une couche. Garder `max_layers` comme
   garde-fou optionnel, sans valeur par défaut basse, et supprimer `max_layers=32` dans `pipeline.py`.
4. **Ne pas** rendre les couches disjointes. Supprimer la logique `assigned` qui empêche un centre
   d'apparaître dans plusieurs couches, ainsi que le repli sur des couches à une seule tuile.
5. Tests :
   - chaque couche est sans chevauchement (`validate_no_overlap`) ;
   - l'union des centres de toutes les couches couvre tous les pixels ;
   - sur une image uniforme avec un champ d'orientation constant (label 0), la première couche a une
     densité de pavage ≥ 0,9 (pixels couverts / pixels de l'image, bords exclus).

Note de performance : sur une grande image, cela produit beaucoup de couches (de l'ordre de tSize²).
C'est le comportement du papier. Si les tests deviennent trop lents, les faire tourner sur de petites
images (≤ 64×64, tuile ≤ 8) plutôt que de modifier l'algorithme.

### T7 — Performance (corrige C6) — partielle : T7.1 ✅, T7.2 ⬜, T7.3 ✅ sans objet

1. ✅ Vectoriser `build_orientation_neighbors` :
   - précalculer la liste des décalages `(dy, dx)` avec `0 < dy² + dx² ≤ (√2·tSize)²` et
     `(dy > 0) ou (dy == 0 et dx > 0)` ;
   - pour chaque décalage, générer les paires valides avec NumPy (indices de site décalés et masque
     des bords), puis concaténer.

   Test : le résultat est identique (après tri) à l'ancienne fonction sur une image 12×12, tuile 4.
2. ⬜ **(Ouverte, à faire après T2bis, sur les sommes.)** Brancher les summed-area tables pour D_avoid. Le gradient est intégré dans un repère tourné pour
   chacun des 32 angles, ce qui permet de réutiliser `RotatedIntegralTables` pour une image à un canal.
   Valider la convention de rotation de `ndimage.rotate` par un test qui compare, pour quelques
   pixels et quelques angles, le résultat à la version force brute (tolérance relative ≤ 5 %, due à
   l'interpolation). Si cette validation échoue, **s'arrêter et signaler** ; ne pas ajuster la
   tolérance.
3. ✅ Supprimer le second appel à `compute_data_costs` dans `visibility.py`. C'est sans objet si T8
   supprime ce mode.

### T8 — Nettoyage (C7) — ✅ réalisée (le mode `direct` doit encore être confirmé par l'utilisateur)

1. Rendu : remplir le fond avec une couleur de joint, paramètre `grout_colour=(40, 40, 40)`, au lieu
   de `image.copy()`.
2. Supprimer l'aller-retour label → angle → label dans `_pack`.
3. Mode `packing_method="direct"` : le supprimer, ou le réécrire avec la même construction de graphe
   que T4. **Demander à l'utilisateur** avant de supprimer une option publique.
4. Supprimer `rasterize_square` (`tiles.py`) s'il reste inutilisé.
5. Mettre à jour `README.md` : la phrase « une tuile ne peut appartenir qu'à une couche » est fausse
   pour le papier de 2010.

---

## Points de décision à remonter à l'utilisateur (ne pas trancher seul)

- ~~La normalisation de T2 (moyennes dans [0,1]).~~ Tranché : on revient aux sommes du papier
  (T2bis).
- **`gap_weight`** : avec les sommes, `gap_weight = 1` (éq. 4) est négligeable devant `D_p`. Voir
  la décision ouverte dans T2bis.
- Supprimer ou conserver `packing_method="direct"` : il a été supprimé en T8, **à faire confirmer**.

---

## Suivi (après la passe T1–T8 de Haiku)

T1–T8 sont faites, ainsi que les corrections de la relecture (comptage de `max_iterations`, coûts
calculés une seule fois, énergie courante mise en cache, `gap_weight` paramétrable, suppression de
`visibility.py`). Pour les tâches encore ouvertes, voir le tableau « État des tâches » en tête de
document.

### Nettoyage — ⬜ ouverte

- supprimer la ligne morte `unary = np.empty(...)` dans `build_orientation_field` ;
- supprimer la variable inutilisée `iterations` dans `pipeline.py::_pack`.

### T2bis — Retour aux sommes des éq. 6–7, intensités dans [0,1] — ⬜ ouverte, à faire en premier

**Pourquoi.** Le papier écrit des **sommes** sans normalisation :
- `D_align = we · max_i ‖Σ_{R_i} I − Σ_{B_i} I‖` ;
- `D_avoid = wv · Σ_{T} ‖g‖`.

T2 les a remplacées par des moyennes. C'est un écart, qui casse aussi l'équilibre avec le lissage :
celui-ci grandit comme tSize² avec le voisinage dense, alors que des moyennes restent de l'ordre
de 1.

Mesure faite sur `starry_input_small.png` (ordres de grandeur, pour un pixel) :

| Intensités | tSize | D_avoid (médiane) | \|D_align\| max | Lissage dense `ws·π/4·π·tSize²` |
|---|---|---|---|---|
| [0,255] | 30 | 2,2·10⁶ | 9,9·10⁶ | 4,4·10⁴ |
| [0,1] | 30 | 8,6·10³ | 3,9·10⁴ | 4,4·10⁴ |
| [0,1] | 8 | 590 | 2,8·10³ | 3,2·10³ |

Avec des intensités dans **[0,1]**, les trois termes de l'étape d'orientation sont du même ordre et
grandissent tous comme tSize². Les poids `we = −50`, `wv = 20`, `ws = 20` prennent alors leur sens.
C'est la lecture retenue.

**Implémentation.**
1. Intensités : calculer les coûts de données sur `I = image / 255` (RGB dans [0,1]). Le rendu
   continue d'utiliser l'image d'origine pour la couleur des tuiles.
2. Gradient : `g = sobel_magnitude(image / 255)`, avec l'opérateur de Sobel standard non normalisé
   (`ndimage.sobel`), comme dans le papier. Remplacer `normalized_gradient` par une fonction
   `unit_gradient(rgb)` qui fait ce calcul. Supprimer la division par `4·255·√2` et le `clip`.
3. Les sommes sont calculées comme **moyenne × aire nominale**, pour éviter deux biais de
   discrétisation :
   - `D_avoid = wv · mean_T(g) · tSize²` ;
   - `D_align = we · max_i ‖mean_{R_i}(I) − mean_{B_i}(I)‖ · (tSize²/2)`.

   Dans le cas continu, cela vaut exactement la somme du papier. Sans cette précaution, un carré
   tourné rastérisé n'a pas le même nombre de pixels dans R_i et dans B_i, ce qui crée un faux
   contraste sur une image uniforme ; et une tuile coupée par le bord de l'image paraîtrait moins
   chère. Documenter ce choix dans la docstring.
4. Régions B_i : épaisseur `tSize/2` au lieu de `max(2, tSize/4)`, pour que B_i ait la même aire
   nominale que R_i (figure 3).
5. Supprimer la division par `255·√3` dans le calcul du contraste.
6. Appliquer les mêmes changements partout : `_compute_exact_costs_numba`, `compute_data_costs`,
   `edge_alignment_score` et `rotated_integrals.py`.
7. GCO : garder `cost_scale = 100`. Ajouter dans `bindings.cpp` une vérification qui lève une
   erreur si `max|coût| · cost_scale > 1e9` (int32).

**Tests.**
- Sur une image uniforme, D_align vaut 0 (`< 1e-6`) pour tous les angles.
- Sur le même bruit aléatoire lissé, la médiane de D_avoid avec tSize = 16 vaut environ 4 fois
  celle avec tSize = 8 (entre 3,5 et 4,5).
- Sur une marche verticale noir/blanc, avec un pixel à tSize/2 du bord et l'angle 0 :
  `D_align ≈ we · √3 · tSize²/2` (tolérance 10 %).
- Mettre à jour les tests de T2 qui supposaient des moyennes, en expliquant pourquoi dans le
  commit.

**Décision à remonter à l'utilisateur, sans la trancher : le poids du terme de trou.** Avec les
sommes, `gap_weight = 1` (éq. 4 et 15) est négligeable : une tuile n'est gardée que si `D_p < 1`,
alors que D_avoid dépasse environ 350 sur 90 % des positions (tSize = 8). Les zones uniformes
resteraient vides, ce qui contredit les figures du papier. Le papier ne précise pas ce poids.
1. Ne pas changer la valeur par défaut de `gap_weight`.
2. Mesurer, sur l'extrait 96×96 de `starry_input_small.png` avec tSize = 8, le nombre de tuiles
   et le taux de couverture pour `gap_weight ∈ {1, médiane de D_avoid, 2 × médiane de D_avoid}`.
   Enregistrer les trois mosaïques dans `samples/`.
3. Rapporter ces chiffres et les chemins des images à l'utilisateur.

Si les tests du pipeline échouent parce que la mosaïque est vide avec `gap_weight = 1`, passer une
valeur explicite dans ces tests, et le signaler.

### T9 — Voisinage creux en anneau pour l'étape d'orientation — ✅ réalisée

**Problème.** `build_orientation_neighbors` relie chaque pixel à tous les pixels du disque de rayon
`√2·tSize`, soit environ `π·tSize²` arêtes par pixel. Pour une image de 867×691 avec tSize = 30,
cela fait environ 1,7·10⁹ arêtes, ce qui est impossible pour GCO. Mesure actuelle : sur un extrait
96×96 avec tSize = 8, l'alpha-expansion prend environ 74 % des 59 s.

**Justification géométrique.**
- Deux carrés de côté s contiennent chacun un disque de rayon s/2. Si leurs centres sont à une
  distance < s, ils se chevauchent toujours, quelle que soit leur orientation. Ces paires ne seront
  jamais présentes ensemble dans la mosaïque finale, et leur terme `V_pq` ne compte jamais.
- Deux carrés de côté s dont les centres sont à une distance > √2·s ne se touchent jamais.

Les seules paires utiles pour le lissage sont donc celles de l'**anneau** `s ≤ dist ≤ √2·s`. Même
réduit à l'anneau, le voisinage compte environ `π·s²/2` paires par pixel : il faut aussi le
**sous-échantillonner**.

**Implémentation.**
1. Dans `orientation.py`, ajouter
   `build_orientation_neighbors_sparse(height, width, tile_size, directions=16, radii=None)` :
   - par défaut, `radii = [round(0.5·(1+√2)·tile_size)]`, un seul rayon au milieu de l'anneau ;
   - les décalages sont `(round(r·sin θ), round(r·cos θ))` pour `θ = k·π/directions`,
     `k = 0..directions−1` (demi-cercle uniquement, pour ne pas créer chaque paire deux fois) ;
   - supprimer les doublons et le décalage nul, et ne garder que les décalages dont la norme est
     dans `[tile_size, √2·tile_size]` ;
   - générer les paires avec la même méthode vectorisée que `build_orientation_neighbors`.
2. Ajouter à `MosaicCuts` et à `build_orientation_field` un paramètre
   `orientation_neighborhood: Literal["paper", "ring"] = "ring"`. Garder `"paper"` (disque plein)
   pour comparer.
3. **Recalibrer le lissage.** Avec `"ring"`, multiplier les coûts pairwise transmis à GCO par
   `n_paper / n_ring`, où `n_paper` est le nombre de décalages du disque plein et `n_ring` celui
   des décalages retenus. On conserve ainsi le même poids total de lissage par pixel que le papier.
   Documenter ce facteur dans la docstring.

**Pourquoi ce facteur.** Après T2bis, les coûts de données et le lissage du voisinage dense
grandissent tous les deux comme tSize², comme dans le papier. Le facteur `n_paper / n_ring`
conserve exactement cet équilibre avec le voisinage creux. **T9 suppose donc que T2bis est faite.**

**Tests.**
- Tous les décalages de `"ring"` ont une norme dans `[tile_size, √2·tile_size]`. Aucune paire n'est
  en double, et aucune ne sort de l'image.
- Le nombre d'arêtes par pixel intérieur est ≤ `directions·len(radii)`.
- Sur l'image synthétique du disque (64×64, tSize = 8), le champ obtenu avec `"ring"` doit être
  lisse et aligné sur le bord du disque : sur une couronne de pixels autour du bord, l'orientation
  médiane doit être à moins de 2 labels de l'orientation tangente attendue, modulo 32.

**Vérification visuelle, à fournir à l'utilisateur.** Sur `samples/starry_input_small.png`
recadrée à 96×96 avec tSize = 8, générer pour `"paper"` et pour `"ring"` :
- l'image `field_to_rgb` du champ ;
- la mosaïque ;
- le temps de calcul.

Enregistrer ces images dans `samples/` et donner les chemins et les temps dans le compte rendu.

**Critère d'acceptation.** Avec `"ring"`, l'étape d'orientation est au moins 10× plus rapide que
`"paper"` sur l'extrait 96×96, et une mosaïque 300×300 avec tSize = 12 se termine en moins de
5 minutes. Si ce n'est pas le cas, s'arrêter et rapporter les temps de chaque étape.

---

### T10 — Variante 2007 : couches disjointes et stitching A_s / O_sr — ✅ réalisée

**Compte rendu (implémentation directe par Claude).** Code : `generate_mosaic_layers(disjoint=)`,
`stitch_mosaic_layers_2007`, `gap_energy_2007`, `MosaicCuts(variant=, gradient_weight=)` et
`--variant` / `--gradient-weight` dans la CLI. Tests : `tests/test_variant_2007.py`, dont un test
par force brute qui vérifie l'optimalité du cut sur 6 instances de 16 tuiles. Mesures sur
l'extrait 96×96 de `starry_input_small.png` avec tSize = 8, orientation commune :

| Champ | Couches disjointes (taille moyenne : 10 premières / 10 dernières) | wg = 0 | 0,5 | 1 | 2 | 2010 (`gap_weight = 1`) |
|---|---|---|---|---|---|---|
| `ws = 20` (champ à 99,4 % au label 0) | 81 couches (112 / 115) | 121 tuiles, couverture 100 % | 121, 100 % | 121, 98,8 % | 72, 58,5 % | 52, 43,2 % |
| `ws = 2` (29 labels) | 96 couches (115 / 33) | 119, 90,9 % | 118, 90,4 % | 118, 90,4 % | 72, 54,8 % | 66, 45,4 % |

Constats :
- **fragmentation** confirmée dès que le champ varie : les dernières couches ont environ trois fois
  moins de tuiles que les premières ;
- **`wg`** : la couverture ne change presque pas jusqu'à 1, puis s'effondre à 2. Une valeur par
  défaut de 1 semble raisonnable ; **à confirmer par l'utilisateur** ;
- **hors T10, à traiter** : avec les réglages par défaut (`ws = 20`, voisinage `"ring"`), le champ
  d'orientation de l'extrait est presque uniforme (9 165 pixels sur 9 216 au label 0). Il faut
  vérifier le facteur `n_paper / n_ring` de T9 combiné aux sommes de T2bis. La couverture de 2010,
  inférieure à 50 %, confirme aussi la décision ouverte sur `gap_weight`.

#### Spécification d'origine

**Référence.** `papers/Simulating classic mosaics with graph cuts.pdf` (Liu, Veksler, Juan,
EMMCVPR 2007), §3.3 et §3.4, tableau 1, éq. 9–12. **Ne pas modifier le comportement par défaut
(2010)** : tout passe par une option.

**Historique.** La toute première implémentation (`98ac7e8`) ressemblait à la version 2007, mais
elle était fausse : grille de centres, `exclusive = py.size` (l'aire totale au lieu de l'aire
exclusive), arêtes symétriques (deux tuiles qui se chevauchent pouvaient être gardées) et
suppression gloutonne des chevauchements. **Ne pas la restaurer** : repartir du code actuel.

**Rappel du modèle 2007.**
- **Couches** : chaque tuile candidate (un centre par pixel, orientation φ*(p)) appartient à
  **exactement une** couche. Chaque couche est sans chevauchement. Construction : départ en un pixel
  s qui n'est encore dans aucune couche, puis croissance gloutonne par distance croissante, en
  sautant les centres déjà utilisés dans une couche précédente.
- **Stitching de Mc avec une couche M** : une variable binaire par tuile de S = Mc ∪ M (sans les
  tuiles communes). Voisinage N = {(s, r) | s ∈ Mc, r ∈ M, T_s ∩ T_r ≠ ∅}, **uniquement les paires
  qui se chevauchent**. Pas de lissage d'orientation, pas de terme d'alignement.
  - Unaires : tuile gardée → `wg·|g_s|` avec `|g_s| = Σ_{q∈T_s} g(q)` ; tuile retirée → `A_s`,
    nombre de pixels de T_s qui ne sont couverts par **aucune** tuile de l'autre couche.
  - Paires (s ∈ Mc, r ∈ M) : les deux gardées → ∞ ; les deux retirées → `O_sr`, nombre de pixels de
    T_s ∩ T_r ; sinon 0.
  - Comme chaque couche est sans chevauchement, un pixel est couvert au plus deux fois. Pour toute
    solution finie, `E = |G(R)| − |G(M) ∩ G(Mc)| + wg·Σ_{t∈R}|g_t|` (éq. 10–11), où G(·) est
    l'ensemble des pixels non couverts.
- **Acceptation** : on remplace Mc par R seulement si
  `Ẽ(R) = |G(R)| + wg·Σ_{t∈R}|g_t|` (éq. 12) diminue.

**Implémentation.**
1. `layers.py` : ajouter `disjoint: bool = False` à `generate_mosaic_layers`. Si `disjoint`,
   sauter dans la boucle tout centre déjà présent dans `center_covered`
   (`if ignored[y, x] or (disjoint and (y, x) in center_covered): continue`). Le point de départ
   reste tiré parmi les pixels non couverts.
2. `stitching.py` : ajouter `stitch_mosaic_layers_2007(current, incoming, height, width, tile_size,
   orientations, gradient, gradient_weight)`.
   - Rasteriser chaque couche en une carte d'identifiants `int32` (`-1` = trou) avec `tile_pixels`.
   - `O_sr` : compter les paires `(id_c, id_i)` avec `id_c ≥ 0` et `id_i ≥ 0` (`np.unique(...,
     return_counts=True)` sur `id_c * n_i + id_i`). Ces paires forment N : **ne pas** utiliser la
     double boucle sur Pc × Pi.
   - `A_s` : pour une tuile de Mc, compter les pixels de T_s où `id_i == -1` ; symétriquement pour
     M.
   - Les tuiles présentes dans les deux couches sont gardées d'office et retirées du graphe. Leurs
     pixels sont considérés comme couverts dans les deux cartes.
   - Convention de `stitch_mosaic_layers` : Pc `cost0 = A_s`, `cost1 = wg·|g_s|` ; Pi
     `cost0 = wg·|g_r|`, `cost1 = A_r`. Arête `(pi, pc)` : poids direct = capacité infinie (même
     calcul que l'actuel `infinite_capacity`), `reverse_weights = O_sr`.
   - `gradient` est `unit_gradient(image)` (T2bis). `|g_s|` peut être calculé par somme directe
     sur `tile_pixels` ; une summed-area table n'est pas demandée ici.
3. `energy.py` : ajouter `gap_energy_2007(tiles, height, width, tile_size, orientations, gradient,
   gradient_weight)` qui renvoie `inf` en cas de chevauchement, sinon
   `nombre de pixels non couverts + wg·Σ|g_t|`.
4. `pipeline.py` et `cli.py` : ajouter `variant: Literal["2010", "2007"] = "2010"` et
   `gradient_weight: float = 1.0` (wg). Avec `"2007"` : `disjoint=True`, stitching et énergie 2007,
   même boucle d'acceptation et même comptage de `max_iterations`. **L'étape d'orientation reste
   celle de 2010** (même champ φ*, même voisinage).
5. Corriger la documentation périmée : `README.md:179` et `ROADMAP.md:590` disent « couches
   candidates disjointes ». Écrire que c'est le cas seulement pour `variant="2007"`.

**Tests.**
- `disjoint=True` : aucune tuile `(x, y, label)` n'apparaît dans deux couches, chaque couche passe
  `validate_no_overlap`, et l'union des centres est l'ensemble de tous les pixels.
- Exemple de la fig. 3 : deux tuiles qui se chevauchent, une par couche, avec `wg = 0`. Le résultat
  garde la tuile dont l'aire exclusive est la plus grande, et jamais les deux.
- **Test par force brute** : sur une petite image (24×24, tSize = 6, deux couches aléatoires
  disjointes), énumérer tous les sous-ensembles sans chevauchement de S. Vérifier que le résultat de
  `stitch_mosaic_layers_2007` minimise `gap_energy_2007` parmi eux (à 1e-6 près), et que pour
  chacun l'énergie du graphe vaut `gap_energy_2007 − |G(M) ∩ G(Mc)|`. Limiter |S| à environ 16
  tuiles.
- Pipeline `variant="2007"` sur l'extrait 48×48 : pas de chevauchement, et `Ẽ` décroît au fil des
  stitchings acceptés.

**Point de décision (ne pas trancher seul).** L'échelle de `wg` : avec des intensités dans [0,1],
`|g_s|` est de l'ordre de tSize² fois le gradient moyen. Sur l'extrait 96×96 avec tSize = 8,
mesurer le taux de couverture et le nombre de tuiles pour `wg ∈ {0; 0,5; 1; 2}`. Enregistrer les
mosaïques dans `samples/` et rapporter chiffres et chemins à l'utilisateur. Rapporter aussi le
nombre de couches générées et la taille moyenne des 10 dernières couches (fragmentation attendue).

---

### T11 — Orientation : comparaison avec le code legacy — ✅ réalisée

Fait suite à `DIFFERENCES.md` et à la lecture de `legacy/mosaic/source`.

**Corrigé.**
1. **Lissage (D8/D11).** T2bis (intensités dans [0,1]) combinée à `ws = 20` donnait un champ constant.
   La valeur par défaut est maintenant `ws = 1`. L'échelle [0,255] (équivalente à `ws = 20/255` ici)
   n'est pas meilleure : le lissage devient négligeable et les tuiles voisines sont presque
   indépendantes (écart moyen de 16,7° sur Starry, contre 22,5° au hasard).
2. **Régions B tronquées** (absent de `DIFFERENCES.md`). Le noyau Numba parcourait une fenêtre de
   rayon `√2·s/2 + 2`, alors que B s'étend jusqu'à `1,118·s`. La troncature dépendait de l'angle et
   changeait la meilleure orientation de 26 % des pixels pour s = 12 et 37 % pour s = 20.
3. **Voisinage `"grid"`** (D11) : grille 4-connexe, comme dans le code legacy. Rendu proche de
   `"ring"`, 10 à 20 fois plus rapide. À `ws` égal il lisse un peu plus ; `ws = 0.5` s'en rapproche.

**Volontairement non porté.**
- **D1 (somme du gradient sur 4 bandes)** : sur un bord droit, ce coût préfère une tuile tournée de
  20 à 45°, car il récompense la plus longue corde. Vérifié par somme directe pixel par pixel.
- **D3 à D7, D9, D10, D12** : effet mineur ou artefacts de bord du code legacy. Seule exception
  possible plus tard : le gradient par canal (D3), qui voit les bords purement chromatiques.

**Erreurs relevées dans `DIFFERENCES.md`.**
- `generateOri()` est bien exécuté : `buildLabelsFast()` l'appelle quand `ori_map == NULL`.
- Le document laisse le stitching hors périmètre, or le code legacy utilise l'énergie de **2007** (aire
  des joints, `WG = 0.0015`), pas l'éq. 4 de 2010. C'est l'autre grande différence visible.

**Décidé par l'utilisateur (2027-01-01).** `variant="2007"` est la valeur par défaut. Avec `"2010"` et
`gap_weight = 1`, la couverture n'est que d'environ 40 % sur Starry, contre 80 à 90 % avec `"2007"`.

### Fusion des deux branches `main` (2027-01-01)

La branche locale (`38b2dcd`, `6ab5ee8` : placement direct par fenêtres, génération de colonnes,
stitching 2007 en option, voisinage `grid4`) et `origin/main` (`2dddf50`, `6c56c14` : GIF du
stitching, variante 2007, couches disjointes, T11) sont fusionnées en conservant les deux
comportements et tous les tests des deux côtés.

**Décidé par l'utilisateur (2027-01-01, fusion).** Les valeurs par défaut sont celles de la branche
locale : `placement="lns"` (énergie 2010), `ws = 20`, `grid4`, alpha-expansion jusqu'à convergence,
et `stitching="2010"` avec `placement="stitch"`. La décision ci-dessus (`variant="2007"` par défaut)
valait pour le pipeline couches + stitching seul ; ce pipeline se retrouve avec `variant="2007"`,
alias qui sélectionne aussi `placement="stitch"`.

- `variant` et `gradient_weight` sont des alias de `stitching` et `edge_weight`. Le poids `wg` par
  défaut est 0,015 avec les deux (la branche d'origine utilisait 1 ; `wg = 1` reste disponible).
- Les voisinages `ring` (T9) et `grid` (T11) sont conservés avec leur mise à l'échelle : à
  `ws = 20` le champ y est constant, les utiliser à `ws = 1`.
- `D_avoid` reste la somme littérale de l'éq. 7 (T2bis), sans normalisation par la surface nominale.
- `stitch_mosaic_layers_2007` et `gap_energy_2007` sont réécrits en vectorisé, comme le reste du
  code local ; leur optimalité est vérifiée par force brute dans `tests/test_stitching.py` (le fichier
  `tests/test_variant_2007.py` cité en T10 n'a jamais été committé).
- CLI : `--gif` donne le GIF du stitching avec `--placement stitch`, sinon celui du champ
  d'orientation (usage antérieur de la branche locale) ; `--gif-expansions` donne toujours le champ.
