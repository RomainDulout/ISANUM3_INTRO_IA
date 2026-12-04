# Projets · Trois commandes clients

Vous travaillez dans un petit cabinet de conseil en données. Trois clients ont envoyé une demande. Chaque projet se traite comme une mission réelle : le client vous transmet ses données telles qu'elles sortent de ses systèmes, vous explique son besoin avec ses mots, et attend un résultat utilisable.

**Pour chaque mission, le client attend :**
- un notebook propre et commenté, qui va de son fichier brut jusqu'au résultat ;
- une courte note de synthèse (dix lignes au plus, sans jargon) qui répond à sa question ;
- un notebook réutilisable : le client le relancera lui-même sur **un nouveau lot de données au même format**, que vous n'aurez jamais vu.

Les données sont dans le dossier `donnees/`. Les entreprises sont fictives ; les données sont réelles.

---

## Mission 1 · Un fabricant de béton prêt à l'emploi

> « Nous fabriquons des bétons sur mesure pour les chantiers du Sud-Ouest. Chaque client exige une résistance minimale. Aujourd'hui, pour la vérifier, nous coulons des éprouvettes et nous attendons 28 jours avant de les écraser. Quand un lot est trop faible, il est trop tard ; alors, par précaution, nous mettons souvent plus de ciment que nécessaire, ce qui nous coûte cher et alourdit notre bilan carbone.
>
> Nous voudrions pouvoir estimer la résistance d'un béton **dès sa recette**, et savoir quelle confiance accorder à cette estimation. Vous trouverez ci-joint l'historique des essais de nos deux laboratoires. Nos techniciens ne remplissent pas toujours toutes les cases, et chaque laboratoire a ses habitudes de saisie. »
>
> *Le directeur technique*

**Fichier transmis.** `projet_beton.csv` : une ligne par éprouvette. Quantités en kilogrammes par mètre cube de béton.

| Champ | Description fournie par le client |
|---|---|
| `id_eprouvette`, `laboratoire` | identifiant de l'éprouvette, laboratoire d'essai |
| `ciment_kg_m3`, `eau_kg_m3` | ciment, eau |
| `laitier_kg_m3`, `cendres_volantes_kg_m3` | additifs qui remplacent une partie du ciment (facultatifs) |
| `adjuvant_kg_m3` | fluidifiant (facultatif) |
| `gravillons_kg_m3`, `sable_kg_m3` | granulats |
| `age_jours` | âge de l'éprouvette le jour de l'essai |
| `resistance_MPa` | résistance à la compression mesurée |

---

## Mission 2 · Une coopérative de raisins secs

> « Nous conditionnons deux variétés de raisins secs, l'**Ambre** et la **Brune**, vendues sous deux marques et à deux prix différents. Les grains se ressemblent beaucoup et le tri final est fait à la main. Résultat : des clients trouvent des grains de l'autre variété dans leurs sachets, et la grande distribution menace de nous déréférencer.
>
> Une caméra mesure déjà la forme de chaque grain sur la chaîne. Nous voudrions la relier à une trieuse automatique : pour chaque grain, un logiciel déciderait à partir de ces mesures s'il s'agit d'Ambre ou de Brune, et l'enverrait dans le bon bac. Avant d'investir, nous voulons savoir combien de grains ce logiciel enverrait dans le mauvais bac : combien de grains d'Ambre finiraient dans les sachets de Brune, et combien de grains de Brune dans les sachets d'Ambre.
>
> Le fichier ci-joint contient des grains dont la variété a été vérifiée par notre responsable qualité. Les étiquettes ont été saisies à la main par plusieurs opérateurs. »
>
> *La responsable qualité*

**Fichier transmis.** `projet_raisins.csv` : une ligne par grain. Mesures en pixels sur l'image de la caméra.

| Champ | Description fournie par le client |
|---|---|
| `id_grain`, `ligne_tri` | identifiant du grain, ligne de la chaîne (1, 2 ou 3) |
| `aire_px`, `perimetre_px` | surface et longueur du contour du grain |
| `grand_axe_px`, `petit_axe_px` | longueur et largeur du grain |
| `excentricite` | allongement, de 0 (rond) à 1 (très allongé) |
| `aire_convexe_px` | surface de la plus petite forme convexe qui entoure le grain |
| `remplissage` | part du rectangle englobant occupée par le grain (de 0 à 1) |
| `variete` | Ambre ou Brune |

---

## Mission 3 · Une plateforme d'écoute musicale en ligne

> « Nos morceaux sont classés par genre, mais nos abonnés ne cherchent pas un genre : ils cherchent une ambiance, pour courir, pour travailler, pour une soirée. Nous voulons lancer des **playlists d'ambiance** générées automatiquement, et nous n'avons aucune idée du nombre de playlists qu'il faudrait.
>
> Notre logiciel d'analyse audio calcule déjà plusieurs caractéristiques pour chaque morceau. Proposez-nous des playlists : combien, lesquelles, quel nom leur donner, et quels morceaux typiques les représentent. Le fichier ci-joint est un extrait de notre catalogue, assemblé à partir de plusieurs exports. »
>
> *Le responsable éditorial*

**Fichier transmis.** `projet_musique.csv` : une ligne par morceau.

| Champ | Description fournie par le client |
|---|---|
| `id_morceau`, `titre`, `artiste`, `date_sortie` | identification du morceau |
| `popularite` | popularité sur la plateforme (de 0 à 100) |
| `duree_s` | durée en secondes |
| `dansabilite`, `energie`, `positivite` | caractère dansant, énergique, joyeux (de 0 à 1) |
| `paroles` | part de voix parlée (de 0 à 1) |
| `acoustique`, `instrumental` | probabilité que le morceau soit acoustique, sans voix (de 0 à 1) |
| `public` | probabilité d'un enregistrement en public (de 0 à 1) |
| `volume_dB` | volume sonore moyen, en décibels (toujours négatif) |
| `tempo_bpm` | tempo, en battements par minute |

