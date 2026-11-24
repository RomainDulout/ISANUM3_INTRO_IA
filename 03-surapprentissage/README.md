# Séance 2 (suite) · Surapprentissage et régularisation

Un modèle peut-il **trop bien** apprendre ? Avec seulement 30 diamants pour apprendre, on observe un modèle apprendre ses données par cœur et se tromper lourdement sur de nouveaux diamants. On voit ensuite comment l'éviter : un jeu de validation, la régularisation Ridge, et l'œil pour repérer un score trop beau pour être vrai.

## Pour commencer

```bash
uv sync
uv run jupyter lab
```
Ouvrez ensuite `03-surapprentissage/NB03_surapprentissage.ipynb`. Utilisez **le même prénom qu'au NB01**.

## Au programme

| Exercice | Contenu | |
|---|---|---|
| 0 | Démarrer : 30 diamants d'entraînement, 200 de validation, le reste en test | socle |
| 1 | La parabole codée à la main (descente de gradient), puis des polynômes de plus en plus souples : erreurs d'entraînement et de test | socle |
| 2 | Sous-apprendre, surapprendre : trois courbes et leurs erreurs (et le curseur de degré) | socle |
| 3 | Entraînement, validation, test : ne jamais régler le modèle avec le test, puis faire soi-même le découpage 60 / 20 / 20 | socle |
| 4 | Ridge : le curseur alpha, Ridge codé à la main sur la parabole, puis le degré 12 | socle |
| 5 | Le modèle (presque) parfait : trouvez la fuite | socle |
| ⭐ | Lasso : le modèle qui fait le tri | bonus |
| ⭐⭐ | La validation croisée (aperçu) | bonus |
| ⭐⭐⭐ | Divisez l'erreur par deux, honnêtement (le défi du NB02, avec une validation) | bonus |

*Données : Diamonds (ggplot2, H. Wickham).*

*© Romain Dulout, UPPA. Supports de cours originaux : toute reproduction ou réutilisation, même partielle, nécessite l'accord de l'auteur.*
