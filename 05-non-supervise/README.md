# Séance 4 · Non supervisé : segmenter les clients d'un grossiste

Un grossiste connaît les dépenses de ses 440 clients, rayon par rayon, mais pas leur type (restaurant, épicerie…). Peut-on retrouver des groupes de clients sans qu'on nous les donne ? On prépare les données, on code k-means soi-même avant d'utiliser celui de scikit-learn, on choisit le nombre de groupes, on les décrit et on les vérifie. L'ACP résume enfin les 6 dépenses en 2 axes pour voir tous les clients sur un seul graphique.

## Pour commencer

```bash
uv sync
uv run jupyter lab
```
Ouvrez ensuite `05-non-supervise/NB05_clients.ipynb`. Utilisez **le même prénom qu'au NB01**.

## Au programme

| Exercice | Contenu | |
|---|---|---|
| 0 | Démarrer : 440 clients, 6 rayons, pas de réponse | socle |
| | Pour commencer : k-means pas à pas (widget) | découverte |
| 1 | Des dépenses très inégales : logarithme et normalisation | socle |
| 2 | Coder k-means vous-même | socle |
| 3 | Le k-means de scikit-learn, sur les données préparées puis sur les montants bruts | socle |
| | Le piège du départ : le minimum local | pause cours |
| 4 | Combien de groupes ? Inertie et silhouette | socle |
| 5 | Faire parler les groupes | socle |
| 6 | Ce qu'on avait caché : le type de client | socle |
| 7 | Voir les 440 clients sur une seule image : l'ACP | socle |
| 8 | Que veulent dire les axes ? | socle |
| ⭐ | Les clients atypiques | bonus |
| ⭐⭐ | Plusieurs départs pour votre k-means | bonus |
| ⭐⭐⭐ | Une photo en 16 couleurs | bonus |

*Données : Wholesale Customers (M. Cardoso, UCI Machine Learning Repository, 2014, CC BY 4.0) ; image d'exemple fournie avec scikit-learn.*

*© Romain Dulout, UPPA. Supports de cours originaux : toute reproduction ou réutilisation, même partielle, nécessite l'accord de l'auteur.*
