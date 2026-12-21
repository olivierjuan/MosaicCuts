# Le stitching comme problème de génération de colonnes

Ce document reformule l'étape 2 du papier *Generating Classic Mosaics with Graph Cuts* (§6.2 :
génération de couches candidates, puis stitching) comme un **programme linéaire en nombres entiers
résolu par génération de colonnes** (décomposition de Dantzig-Wolfe).

- Une **colonne** est un *pattern* : un ensemble de tuiles (position, orientation) qui ne se
  chevauchent pas, restreint à une zone de l'image.
- Le **maître** choisit, sur toute l'image, quelle partie de pattern retenir dans chaque zone. Il
  cherche à couvrir le plus possible de l'image tout en minimisant les coûts d'alignement,
  d'évitement des contours et de lissage.

Le champ d'orientation `φ*` de l'étape 1 (alpha-expansion) est supposé connu. La section 8
explique comment s'en affranchir.

---

## 1. Rappel : ce que fait le papier

À `φ*` fixé, le papier minimise sur les variables de visibilité `v` :

```
E(v) = Σ_p (1 − v_p) + Σ_p v_p · D_p(φ*_p) + Σ_{p,q ∈ N} V_pq(v_p, v_q)
```

`V_pq` vaut ∞ si les tuiles centrées en p et q se chevauchent, et `ws·|φ*_p − φ*_q|_(π/2)` sinon.
Le papier montre que ce problème est NP-difficile (c'est un problème de *packing*), puis l'approche
de façon heuristique :

1. il construit `m` couches gloutonnes `v¹ … vᵐ`, chacune sans chevauchement ;
2. il les **fusionne deux à deux** (`vc` ⊕ `vi`) par une coupe minimale exacte sur une énergie
   approchée (éq. 13–16) ;
3. il n'accepte une fusion que si l'énergie exacte diminue.

**Limites de cette approche :**
- elle ne fusionne que deux solutions à la fois ;
- elle ne fournit **aucune borne inférieure**, donc aucun moyen de mesurer l'écart à l'optimum ;
- la qualité dépend du hasard dans le tirage des couches et dans l'ordre des fusions.

La génération de colonnes combine **toutes les couches à la fois**, à l'échelle de zones, sous le
contrôle des prix duaux. Elle fournit aussi une borne, donc une mesure de l'écart à l'optimum.

---

## 2. Notations

| Symbole | Signification |
|---|---|
| `P` | pixels de l'image |
| `s` | côté d'une tuile (`tSize`) |
| `τ = (p, θ)` | tuile candidate centrée en `p`, d'orientation `θ` (ici `θ = φ*_p`) |
| `T(τ) ⊂ P` | pixels couverts par la tuile `τ` |
| `𝒯` | ensemble des tuiles candidates : une par pixel, soit `|𝒯| = |P|` |
| `D_τ` | coût de données `D_align + D_avoid` (éq. 5–7) |
| `λ` | poids du terme de trou (`gap_weight`) |
| `w(τ, τ')` | lissage `ws·|θ − θ'|_(π/2)` si `s ≤ ‖p − p'‖ ≤ √2·s` et que les tuiles ne se chevauchent pas |
| `B_1 … B_K` | partition de l'image en **blocs** (zones), par exemple des carrés de côté `k·s` |
| `𝒯_k` | tuiles dont le **centre** est dans `B_k` (une tuile peut déborder du bloc) |

**Coût d'une tuile.** On utilise le coût du papier, avec `c_τ = D_τ − λ`. Le papier compte un
« trou » par pixel sans centre de tuile, ce qui revient à compter les tuiles. Comme toutes les tuiles
ont la même taille, cela revient à maximiser la surface couverte, sauf au bord de l'image. Pour
maximiser exactement la surface couverte, on prend `c_τ = D_τ − λ·|T(τ)|`.

---

## 3. Formulation compacte (une tuile = une variable)

Avec `x_τ ∈ {0,1}`, qui vaut 1 si la tuile `τ` est posée :

```
(F1)  min   Σ_τ c_τ x_τ  +  Σ_{τ,τ'} w(τ,τ') x_τ x_τ'
      s.c.  Σ_{τ : q ∈ T(τ)} x_τ ≤ 1        ∀ q ∈ P        (pas de chevauchement)
            x_τ ∈ {0,1}
```

- La contrainte du pixel `q` est une **inégalité de clique** : toutes les tuiles qui couvrent `q` se
  chevauchent deux à deux. Ces contraintes sont donc plus fortes que les contraintes par paire
  `x_τ + x_τ' ≤ 1`.
- Sans le terme de lissage, (F1) est un problème de **packing pondéré** (set packing).
- Pour une image de 867×691 avec `s = 30`, (F1) compte environ 600 000 variables, 600 000
  contraintes et environ 900 coefficients non nuls par colonne. Sa relaxation linéaire est faible :
  elle accepte par exemple des moitiés de tuiles qui se chevauchent.

La décomposition par blocs renforce cette relaxation : à l'intérieur d'un bloc, on remplace le
polytope de (F1) par l'enveloppe convexe des pavages entiers du bloc.

---

## 4. Décomposition de Dantzig-Wolfe par blocs

### 4.1 Patterns (colonnes)

Un **pattern** `j` du bloc `k` est un ensemble `S_j ⊆ 𝒯_k` de tuiles **qui ne se chevauchent pas**.
Le pattern vide est autorisé. On note `Ω_k` l'ensemble des patterns du bloc `k`, et :

- `c_j = Σ_{τ ∈ S_j} c_τ + Σ_{τ,τ' ∈ S_j} w(τ,τ')` : coût du pattern, lissage interne compris ;
- `a_qj = 1` si `q ∈ ∪_{τ ∈ S_j} T(τ)` : le pattern couvre le pixel `q`.

Une couche du papier, restreinte aux tuiles dont le centre est dans `B_k`, est un pattern de `Ω_k`.
C'est exactement « une partie de pattern ».

### 4.2 Pixels disputés

Un pattern est sans chevauchement par construction. Les contraintes de pixels du maître ne sont donc
utiles que pour les **pixels disputés**, c'est-à-dire ceux que peuvent couvrir des tuiles de deux
blocs différents ou plus :

```
Q = { q ∈ P : q ∈ T(τ) ∩ T(τ') pour τ ∈ 𝒯_k, τ' ∈ 𝒯_l, k ≠ l }
```

`Q` est une bande d'environ `√2·s` pixels de large le long des frontières des blocs.

### 4.3 Problème maître

```
(M)   min   Σ_k Σ_{j ∈ Ω_k} c_j y_j
      s.c.  Σ_k Σ_{j ∈ Ω_k} a_qj y_j ≤ 1        ∀ q ∈ Q        (duale ρ_q ≥ 0, prix du pixel q)
            Σ_{j ∈ Ω_k} y_j = 1                  ∀ k            (duale μ_k, convexité)
            y_j ∈ {0,1}
```

Dans le **problème maître restreint** (RMP), on remplace `Ω_k` par un sous-ensemble `Ω'_k` et on
relâche `y_j ∈ [0,1]`.

Convention de signe : on note `ρ_q ≥ 0` l'opposé de la duale de la contrainte `≤` (de signe négatif
dans un problème de minimisation). `ρ_q` s'interprète comme le **prix** à payer pour occuper le
pixel disputé `q`.

### 4.4 Ce que la décomposition laisse de côté

Le lissage `w(τ, τ')` entre deux tuiles de **blocs différents** n'apparaît pas dans (M). Le
linéariser demanderait des variables pour chaque paire de patterns, ce qui serait quadratique.

C'est la même approximation que fait le papier (éq. 13), qui omet les termes de lissage internes à
`vc` et à `vi`. Sa justification s'applique aussi ici : `φ*` est déjà lisse, donc ces termes sont
petits. En revanche, l'énergie **finale** est toujours évaluée exactement, avec l'éq. 4
(`mosaic_energy`).

---

## 5. Sous-problème (pricing)

Coût réduit d'un pattern `j ∈ Ω_k` :

```
c̄_j = c_j + Σ_{q ∈ Q} ρ_q a_qj − μ_k
```

Le pricing du bloc `k` consiste à trouver le pattern de coût réduit minimal :

```
(SP_k)  min   Σ_{τ ∈ S} ĉ_τ + Σ_{τ,τ' ∈ S} w(τ,τ') − μ_k
        s.c.  S ⊆ 𝒯_k sans chevauchement

        avec  ĉ_τ = c_τ + Σ_{q ∈ T(τ) ∩ Q} ρ_q
```

**C'est le même problème que le stitching**, mais sur un seul bloc, avec des coûts de tuiles
**modifiés par les prix duaux** : une tuile qui déborde sur un pixel disputé « cher » est pénalisée.
Les blocs étant indépendants, on peut traiter tous les pricings en parallèle.

Trois façons de résoudre `SP_k`, de la plus rapide à la plus exacte :

1. **Heuristique gloutonne** : la génération de couches du §6.2.1, avec un tri par distance, en ne
   gardant que les tuiles de coût `ĉ_τ` négatif.
2. **Recherche locale par fusion** : le stitching du papier (éq. 14–16), appliqué au meilleur pattern
   courant et à un pattern glouton, avec les coûts `ĉ_τ`. La fusion est une coupe minimale exacte et
   ne dégrade jamais le pattern. Elle réutilise directement `binary_cut` et `stitch_mosaic_layers`,
   en passant `ĉ` à la place de `D`.
3. **Résolution exacte** : un PLNE sur le bloc, avec les contraintes de clique par pixel et une
   linéarisation du lissage (`z_ττ' ≥ x_τ + x_τ' − 1`, pour les seules paires de l'anneau
   `[s, √2·s]`). Pour un bloc de `4s × 4s`, cela fait au plus quelques milliers de variables, après
   avoir écarté les tuiles de coût `ĉ_τ ≥ 0`. Ces tuiles ne peuvent jamais améliorer un pattern,
   puisque le lissage `w ≥ 0` ne fait qu'ajouter du coût. Un solveur PLNE le résout en quelques secondes.

En pratique, on utilise les heuristiques (1 et 2) pour générer les colonnes, et le pricing exact (3)
seulement pour **prouver** qu'il n'existe plus de colonne de coût réduit négatif, ou pour calculer
une borne.

**Borne lagrangienne**, valide à chaque itération si `SP_k` est résolu exactement (ou si on utilise
une borne inférieure de `SP_k`) :

```
z_LB = z_RMP + Σ_k min(0, c̄*_k)
```

Elle permet d'arrêter la génération de colonnes dès que l'écart `z_RMP − z_LB` est assez petit.

---

## 6. Algorithme

```
Entrées : image, φ*, s, poids (we, wv, ws, λ), taille de bloc k·s

1. Précalculs
   - coûts D_τ de toutes les tuiles candidates (déjà fait dans le pipeline)
   - découpage en blocs B_k, ensembles 𝒯_k, pixels disputés Q
   - table de chevauchement (Δx, Δy, θ, θ') → booléen, comme dans le papier

2. Colonnes initiales, pour chaque bloc k :
   - le pattern vide (garantit que le RMP est réalisable) ;
   - la restriction au bloc B_k de chacune des m couches du §6.2.1 (code existant) ;
   - optionnel : la restriction de la solution obtenue par le stitching du papier, ce qui garantit
     qu'on fait au moins aussi bien que lui.

3. Boucle de génération de colonnes :
   a. résoudre la relaxation linéaire du RMP → ρ, μ, z_RMP
   b. pour chaque bloc k (en parallèle) : pricing heuristique → ajouter les patterns de c̄ < −ε
   c. si aucune colonne n'a été trouvée : pricing exact, pour prouver l'optimalité ou ajouter des
      colonnes
   d. mettre à jour z_LB ; s'arrêter si (z_RMP − z_LB) / |z_RMP| < tolérance

4. Solution entière (price-and-branch) : résoudre le RMP final en PLNE avec toutes les colonnes
   générées. Écart affiché : (z_IP − z_LB) / |z_IP|.

5. Évaluation et finition :
   - énergie exacte (éq. 4) avec mosaic_energy, lissage entre blocs compris ;
   - optionnel : quelques fusions du papier pour corriger le lissage aux frontières des blocs.
```

**Stabilisation.** Les problèmes de packing sont très dégénérés, et les duales oscillent d'une
itération à l'autre. Utiliser un lissage des duales (Wentges : `ρ ← α·ρ_centre + (1−α)·ρ_RMP`,
avec α ≈ 0,8) ou une boxstep.

**Contraintes de pixels à la demande.** `Q` reste grand. On peut démarrer sans contraintes de
pixels, puis ajouter seulement celles que viole la solution courante du RMP. On peut aussi agréger
les pixels disputés qui sont couverts par exactement le même ensemble de tuiles candidates : leurs
contraintes sont identiques.

---

## 7. Liens avec le code existant

| Élément de la génération de colonnes | Code existant |
|---|---|
| coûts `D_τ` | `orientation.compute_data_costs` |
| colonnes initiales | `layers.generate_mosaic_layers`, restreintes à chaque bloc |
| pricing heuristique (fusion) | `stitching.stitch_mosaic_layers` + `_native.binary_cut`, avec des coûts `ĉ` |
| évaluation exacte | `energy.mosaic_energy` |
| solveur LP / PLNE | **nouveau** : HiGHS (`highspy`) ou OR-Tools, licences libres |

Modules à créer :
- `mosaiccuts/colgen/blocks.py` : partition en blocs, `𝒯_k`, `Q`, table de chevauchement ;
- `mosaiccuts/colgen/master.py` : RMP, récupération des duales, PLNE final ;
- `mosaiccuts/colgen/pricing.py` : pricings glouton, par fusion et exact ;
- `mosaiccuts/colgen/solve.py` : la boucle, la stabilisation et les bornes ;
- `MosaicCuts(packing_method="colgen")` : à brancher à côté de la méthode par couches.

---

## 8. Extension : libérer l'orientation dans le pricing

Rien n'oblige le pricing à prendre `θ = φ*_p`. Si on l'autorise à choisir `θ` parmi les 32
orientations, ou dans une fenêtre autour de `φ*_p`, alors :

- `𝒯` passe à `|P| × 32` tuiles candidates, mais seulement dans les sous-problèmes, qui restent
  petits ;
- le maître optimise **en même temps la visibilité et l'orientation**. C'est ce que le papier
  abandonne en séparant ses deux étapes : « too difficult to optimize in all variables
  simultaneously ».
- le lissage entre blocs devient plus important, puisque `φ` n'est plus garanti lisse. Il faudrait
  alors ajouter au coût `ĉ_τ` de chaque tuile proche d'une frontière une pénalité d'écart à `φ*`,
  `γ·|θ − φ*_p|_(π/2)`.

---

## 9. Questions ouvertes

1. **Taille des blocs.** Avec des blocs petits, les pricings sont rapides mais `Q` est grand et
   la relaxation plus faible. Avec des blocs grands, c'est l'inverse. Point de départ : `4s × 4s`,
   soit environ 16 tuiles par bloc.
2. **Poids du trou `λ`.** C'est la même question qu'en T2bis de `REVIEWS.md`. La génération de
   colonnes permet aussi une version **bi-objectif** propre : remplacer `λ` par une contrainte de
   couverture `Σ_j |cov(j)| y_j ≥ (1 − ε)|P|`, qui ajoute une seule ligne au maître, puis tracer
   le front (couverture, coût) en faisant varier ε.
3. **Branchement.** Le price-and-branch (étape 4) suffit sans doute. Un vrai branch-and-price,
   avec un branchement de type Ryan-Foster sur les paires (tuile, pixel disputé), n'est utile que
   si l'écart reste important.
4. **Validation expérimentale.** Sur l'extrait 96×96 de `starry_input_small.png` avec `s = 8`,
   comparer le stitching du papier et la génération de colonnes sur trois critères : énergie
   exacte (éq. 4), taux de couverture et temps de calcul. Afficher aussi `z_LB` : c'est la première
   mesure de l'écart à l'optimum du stitching du papier.

---

## 10. Variante : maître de couverture, avec une valeur duale par pixel

Dans le maître par blocs (§4), seuls les pixels disputés ont une duale ; l'intérieur d'un bloc est
résumé par la seule duale μ_k. Pour obtenir une **carte de prix sur toute l'image**, qui guide la
génération de nouveaux pavages, on écrit une contrainte de couverture pour chaque pixel.

### 10.1 Formulation

Les colonnes `j` sont des **pavages** sans chevauchement, sur toute l'image ou sur une zone
quelconque, sans découpage en blocs ni contrainte de convexité.

```
(MC)  min   Σ_j c_j y_j  +  λ Σ_q g_q
      s.c.  Σ_j a_qj y_j + g_q = 1        ∀ q ∈ P        (duale u_q, libre)
            y_j ≥ 0,  g_q ≥ 0

      avec  c_j = Σ_{τ ∈ j} D_τ + Σ_{τ,τ' ∈ j} w(τ,τ')
```

- `g_q` vaut 1 si le pixel `q` n'est pas couvert. Le trou est compté **par pixel**, ce qui
  correspond exactement à « couvrir le plus possible ». Le papier compte un trou par tuile absente :
  les deux conventions sont équivalentes avec `λ_pixel ≈ λ_tuile / s²`.
- Les égalités jointes à `g_q ≥ 0` interdisent le chevauchement, puisqu'elles imposent
  `Σ_j a_qj y_j ≤ 1`.

### 10.2 Signification des duales

- La variable de trou `g_q` a un coût réduit `λ − u_q ≥ 0`. On a donc **`u_q ≤ λ` pour tout
  pixel**.
- `u_q` est la **valeur marginale de la couverture du pixel `q`** :
  - si `u_q ≈ λ`, le pixel n'est pas couvert, ou mal couvert, et le couvrir rapporte presque tout
    le coût du trou ;
  - si `u_q ≈ 0`, le pixel est couvert et le couvrir davantage n'apporte rien ;
  - si `u_q < 0`, le pixel est **disputé** : plusieurs colonnes intéressantes le veulent, et il
    faut le payer pour l'occuper.
- Une image de `u` peut s'afficher comme une carte de chaleur, à côté de la mosaïque.

### 10.3 Pricing : générer un nouveau pavage guidé par les prix

Coût réduit d'un pavage `j` :

```
c̄_j = c_j − Σ_q a_qj u_q  =  Σ_{τ ∈ j} ĉ_τ + Σ_{τ,τ' ∈ j} w(τ,τ')

avec  ĉ_τ = D_τ − Σ_{q ∈ T(τ)} u_q
```

Le pricing cherche donc un pavage sans chevauchement de tuiles de coût `ĉ_τ` le plus négatif
possible. C'est un problème de packing pondéré, NP-difficile, que l'on traite par heuristique :

1. **Génération de couches guidée** (variante du §6.2.1 du papier) :
   - prendre comme pixel de départ `argmax u_q`, au lieu d'un pixel tiré au hasard ;
   - trier les pixels par distance à ce point de départ, comme dans le papier, ou par `ĉ_τ`
     croissant ;
   - ne placer une tuile que si `ĉ_τ < 0` et qu'elle ne chevauche aucune tuile déjà placée.
2. **Amélioration par fusion** : appliquer le stitching du papier (éq. 14–16) au pavage obtenu et
   à une couche existante, en remplaçant `D` par `ĉ`. C'est une coupe minimale exacte, qui ne
   dégrade jamais le pavage.

Tout pavage de coût réduit `c̄_j < 0` améliore la relaxation linéaire de (MC).

### 10.4 Limites

1. **La borne est faible.** Sans lissage, le coût d'un pavage est la somme des coûts de ses tuiles,
   et ses tuiles ne se chevauchent pas. Une colonne « pavage » est donc la somme de colonnes
   « une tuile », et la relaxation linéaire de (MC) vaut celle de la formulation compacte (F1),
   écrite en couverture. Le lissage interne au pavage ne la renforce que marginalement. Dans cette
   version, le maître sert surtout à **produire des prix**, pas à prouver qu'on est proche de
   l'optimum.
2. **Les duales sont dégénérées.** Un problème de packing admet de nombreuses solutions duales
   optimales. Un simplexe renvoie une solution extrême, souvent creuse et instable d'une itération
   à l'autre. Pour une carte de prix lisse et interprétable :
   - résoudre le maître par **point intérieur sans crossover** (HiGHS IPM), qui donne des duales
     proches du centre de la face optimale ;
   - lisser les duales d'une itération à l'autre (Wentges, §6).

### 10.5 Ce que le coût réduit garantit, et ce qu'il ne garantit pas

Le coût réduit est **le bon critère** pour construire un nouveau pattern : c'est exactement le
critère qui dit si ce pattern fait baisser le coût du maître. Mais la garantie porte sur la
**relaxation linéaire**, pas sur la mosaïque entière :

| Garanti | Non garanti |
|---|---|
| un pattern de `c̄ < 0` fait baisser la valeur du RMP relâché | qu'il fasse baisser le coût de la meilleure **mosaïque entière** |
| s'il n'existe aucun pattern de `c̄ < 0`, la relaxation est optimale | que l'heuristique de pricing trouve un pattern de `c̄ < 0` quand il en existe un |
| les prix tiennent compte de toutes les colonnes à la fois | que les prix reflètent le lissage entre patterns, qui n'est pas dans le maître |

Deux risques pratiques :
- **Des prix peu informatifs** quand la relaxation est faible (§10.4). La solution fractionnaire
  peut couvrir chaque pixel avec plusieurs « moitiés de tuiles », et les prix deviennent alors
  presque uniformes. Les prix du maître par blocs (§4), sur les pixels disputés, sont plus fiables.
- **Un écart entre relaxation et solution entière** : un pattern très utile en fractionnaire peut ne
  jamais apparaître dans la solution entière.

**Critère complémentaire, lié à la solution entière courante.** Si l'objectif immédiat est de faire
baisser le coût de la mosaïque courante `vc` par une fusion du papier, le critère le plus direct
est le **gain d'échange** d'une tuile `τ` :

```
gain(τ | vc) = c_τ − Σ_{τ' ∈ vc, τ' chevauche τ} c_τ'
```

Une tuile de gain négatif remplace avantageusement les tuiles de `vc` qu'elle chevauche. Ce critère
utilise des prix « primaux », lus sur la solution entière, et non des prix duaux. Il est exact pour
une tuile isolée, mais ne tient pas compte des interactions entre tuiles ajoutées : c'est la coupe
minimale de la fusion qui les arbitre.

**Recommandation : combiner les deux critères** pour construire une nouvelle couche.
- Les prix duaux `u_q` disent **où** l'image a besoin de tuiles : ils donnent le point de départ
  et le tri des pixels.
- Le gain d'échange dit **quelles tuiles** gagnent contre la solution courante : il sert de filtre
  `gain(τ | vc) < 0`.

L'expérience du §12 compare ces critères (méthodes B2 et B3).

### 10.6 Combinaison avec le maître par blocs

Les deux maîtres sont complémentaires :
- (MC) et ses prix `u_q` servent à **générer** des pavages sur toute l'image ;
- chaque pavage généré est découpé par bloc et ajouté comme pattern au maître (M) du §4, qui donne
  une **borne** plus forte et la solution entière.

---

## 11. Variante à faible coût : relaxation lagrangienne des contraintes de pixel

On obtient une carte de prix par pixel sans résoudre de programme linéaire, en relâchant les
contraintes de couverture de (MC) écrites sur les tuiles (`x_τ ∈ {0,1}`).

### 11.1 Fonction duale

On associe un multiplicateur `u_q` à chaque contrainte `Σ_{τ ∋ q} x_τ + g_q = 1` :

```
L(u) = min_{x ∈ {0,1}, g ≥ 0}  Σ_τ D_τ x_τ + λ Σ_q g_q + Σ_q u_q (1 − Σ_{τ ∋ q} x_τ − g_q)

     = Σ_q u_q  +  Σ_τ min(0, ĉ_τ)        si u_q ≤ λ pour tout q   (sinon L = −∞)

avec ĉ_τ = D_τ − Σ_{q ∈ T(τ)} u_q
```

Le problème relâché se résout **tuile par tuile** : on prend toutes les tuiles de coût `ĉ_τ < 0`,
même si elles se chevauchent. On obtient :
- `L(u) ≤ z*` pour tout `u ≤ λ` : une **borne inférieure** de l'énergie optimale (même valeur au
  mieux que la relaxation linéaire, §10.4, puisque le sous-problème est trivialement entier) ;
- un ensemble de tuiles qui se chevauchent, à réparer pour obtenir un pavage réalisable.

Cette relaxation ignore le lissage `w` entre tuiles. Il est réintroduit lors de l'évaluation exacte
du pavage réparé.

### 11.2 Sous-gradient et sens de mise à jour

Soit `cov_q(u) = Σ_{τ ∋ q} x_τ(u)` la couverture du pixel `q` par la solution relâchée. Le
sous-gradient de `L` par rapport à `u_q` est `1 − cov_q(u)`. On fait une montée, projetée sur
`u ≤ λ` :

```
u_q ← min(λ, u_q + t · (1 − cov_q(u)))
```

- **Pixel non couvert** (`cov_q = 0`) : `u_q` augmente jusqu'à λ, et les tuiles qui le couvrent
  deviennent moins chères.
- **Pixel couvert plusieurs fois** (`cov_q ≥ 2`) : `u_q` diminue, éventuellement sous 0, et les
  tuiles qui le disputent deviennent plus chères.
- **Pixel couvert exactement une fois** : `u_q` ne change pas.

Pas de Polyak : `t = θ · (UB − L(u)) / ‖1 − cov(u)‖²`, où `UB` est l'énergie du meilleur pavage
réalisable trouvé, avec `θ ∈ (0, 2]`. Diviser θ par 2 après N itérations sans amélioration de
`L`.

Initialisation : `u_q = λ` pour tout `q`. On a alors `ĉ_τ = D_τ − λ·|T(τ)|`, c'est-à-dire le coût
de la tuile dans la formulation par pixel. La première solution relâchée prend presque toutes les
tuiles, avec de nombreux chevauchements, et les prix baissent là où les tuiles se disputent les
pixels.

### 11.3 Algorithme

```
Entrées : D_τ (pour θ = φ*_p), λ, nombre d'itérations, θ initial

u ← λ partout ; UB ← +∞ ; meilleure borne LB ← −∞ ; pavages ← []
répéter :
  1. ĉ_τ = D_τ − Σ_{q ∈ T(τ)} u_q pour toutes les tuiles
  2. relâché : x_τ = 1 si ĉ_τ < 0 ; calculer L(u) ; LB ← max(LB, L(u))
  3. réparation → pavage réalisable P_u :
     - variante A : glouton sur les tuiles de ĉ_τ < 0, par ĉ_τ croissant ;
     - variante B : génération de couche guidée (§10.3.1), point de départ argmax u.
     Évaluer son énergie exacte, mettre à jour UB, ajouter P_u à pavages.
  4. cov_q = Σ_{τ ∋ q} x_τ ; mise à jour de u par sous-gradient (§11.2).
jusqu'à : (UB − LB)/|UB| < tolérance, ou nombre d'itérations atteint

Sorties : pavages (couches candidates), carte u à chaque itération, LB, UB
```

### 11.4 Coût de calcul

Les deux opérations coûteuses sont des **convolutions**, une par orientation :
- `Σ_{q ∈ T(τ)} u_q` pour toutes les tuiles d'orientation `o` : corrélation de `u` avec le masque
  du carré tourné d'angle `o`. On prend ensuite, pour chaque pixel `p`, la valeur du canal
  `φ*_p` ;
- `cov_q` : pour chaque orientation `o`, convolution de l'indicatrice `x · [φ* = o]` avec le même
  masque, puis somme sur les orientations.

Soit 2 × 32 convolutions par itération, par FFT (`scipy.signal.fftconvolve`), ou par summed-area
tables sur des grilles tournées (même outil que T7.2 dans `REVIEWS.md`). Une itération coûte donc à
peu près autant qu'une génération de couche, et beaucoup moins qu'une alpha-expansion.

### 11.5 Lien avec le code

| Étape | Code existant ou nouveau |
|---|---|
| `D_τ` | `orientation.compute_data_costs` |
| réparation, variante B | `layers.generate_mosaic_layers`, avec un point de départ et un filtre `ĉ < 0` en paramètres |
| évaluation exacte | `energy.mosaic_energy` |
| fusion des pavages obtenus | `pipeline._pack` (stitching du papier) : les pavages lagrangiens **remplacent** les couches aléatoires |
| nouveau module | `mosaiccuts/colgen/lagrangian.py` |

---

## 12. Expérience proposée : couches guidées par les prix contre couches du papier

**Question.** Est-ce que des couches générées à partir de la carte de prix `u` donnent, après le
même stitching, une meilleure mosaïque que les couches du papier, et avec moins de couches ?

**Prérequis.** T2bis de `REVIEWS.md` (sommes du papier, intensités dans [0,1]) et une valeur de λ
choisie. Toutes les méthodes utilisent le même `φ*`, les mêmes coûts `D_τ`, le même λ et la même
graine.

**Méthodes comparées.**

| | Couches candidates | Assemblage |
|---|---|---|
| **A** (papier) | §6.2.1 : point de départ au hasard, tri par distance | stitching du papier |
| **B1** | lagrangien, réparation gloutonne par ĉ (variante A) | stitching du papier |
| **B2** | lagrangien, couche guidée (variante B) | stitching du papier |
| **B3** | couche guidée par `u` (point de départ et tri), avec le filtre `gain(τ \| vc) < 0` (§10.5) ; `vc` est la mosaïque courante du stitching | stitching du papier |
| **C** | B2 comme colonnes initiales | génération de colonnes par blocs (§4–6) |

**Jeux de test.**
- `starry_input_small.png` recadrée à 96×96, avec `s = 8` ;
- la même image recadrée à 300×300, avec `s = 12` ;
- l'image synthétique du disque (64×64, `s = 8`), où la mosaïque attendue est facile à juger à l'œil.

**Mesures.**
1. Énergie exacte : on utilise la même convention de trou pour toutes les méthodes, et on rapporte
   à part `Σ D`, le lissage et le nombre de pixels non couverts.
2. Taux de couverture.
3. **Courbe de convergence** : énergie en fonction du nombre de couches fusionnées, comme la
   figure 8 du papier (1, 16, 32, 64 et 98 couches). C'est le critère principal : B devrait
   atteindre l'énergie de A avec moins de couches.
4. Temps de calcul, en séparant génération des couches et stitching.
5. **Écart à la borne** : `(E − LB) / |E|`, avec la meilleure borne lagrangienne `LB`. C'est la
   première mesure de la distance à l'optimum du stitching du papier.

**Sorties à enregistrer dans `samples/`.**
- les mosaïques finales de A, B1, B2 et C ;
- un GIF de la carte `u` au fil des itérations lagrangiennes ;
- les courbes de convergence, sur un même graphique.

**Critère de succès.** B2 atteint une énergie au moins égale à celle de A avec au moins deux fois
moins de couches, ou atteint une énergie strictement meilleure avec le même nombre de couches,
sur les trois jeux de test.
