# Séance 3 · Classification : prédire une panne machine

Une machine-outil tombe parfois en panne. Ses capteurs mesurent la température, la vitesse, le couple et l'usure de l'outil. Peut-on prévoir la panne ? On code soi-même les k plus proches voisins avant d'utiliser scikit-learn, on entraîne et on lit un arbre de décision, on choisit le modèle en fonction de ce que coûtent ses erreurs, puis on combine des arbres en une forêt aléatoire, codée à la main puis avec scikit-learn, et on règle son seuil de décision d'après le coût des erreurs.

## Pour commencer

```bash
uv sync
uv run jupyter lab
```
Ouvrez ensuite `04-classification/NB04_pannes.ipynb`. Utilisez **le même prénom qu'au NB01**.

## Au programme

| Exercice | Contenu | |
|---|---|---|
| 0 | Démarrer : 10 000 cycles, entraînement / validation / test ; les curseurs du cours (k-NN, profondeur d'arbre) | socle |
| 1 | Une panne, c'est rare : le modèle « jamais de panne » | socle |
| 2 | Les k plus proches voisins : les coder vous-même, puis avec scikit-learn, avec et sans normalisation | socle |
| 3 | Choisir k | socle |
| 4 | L'arbre de décision : le lire et le traduire pour un technicien | socle |
| 5 | Un arbre trop profond apprend par cœur | socle |
| 6 | Matrice de confusion, accuracy, recall, precision, F1-score (à la main, puis avec scikit-learn) | socle |
| 7 | La question du directeur : quel modèle coûte le moins cher ? | socle |
| 8 | La forêt aléatoire (Random Forest) : la coder vous-même, puis avec scikit-learn | socle |
| 9 | Le seuil de décision : alerter plus tôt quand une panne ratée coûte cher ; le test final | socle |
| ⭐ | Un modèle linéaire, la Logistic Regression ; le gradient boosting ; donner plus de poids aux pannes ; la courbe ROC | bonus |
| ⭐⭐ | Le cancer du sein | bonus |
| ⭐⭐⭐ | Penser comme un ingénieur | bonus |

*Données : AI4I 2020 Predictive Maintenance Dataset (S. Matzka, UCI, CC BY 4.0) ; Breast Cancer Wisconsin (W. Wolberg et al., UCI, fourni avec scikit-learn).*

*© Romain Dulout, UPPA. Supports de cours originaux : toute reproduction ou réutilisation, même partielle, nécessite l'accord de l'auteur.*
