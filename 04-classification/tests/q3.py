from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q3"
K_VALUES = [1, 3, 5, 7, 9, 15, 25, 51, 101]


def _expected():
    from sklearn.metrics import accuracy_score
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X_train, X_val, X_test, y_train, y_val, y_test = ct._split_failures()
    from sklearn.metrics import recall_score

    train, val, rec = [], [], []
    for k in K_VALUES:
        m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)).fit(X_train, y_train)
        train.append(accuracy_score(y_train, m.predict(X_train)))
        val.append(accuracy_score(y_val, m.predict(X_val)))
        rec.append(recall_score(y_val, m.predict(X_val)))
    return train, val, rec


@test_case(points=1, success_message="✅ À k = 1, l'entraînement est parfait : chaque cycle est son propre voisin.")
def test_curves(train_accuracies, val_accuracies, val_recalls, best_k):
    import numpy as np

    train, val, rec = _expected()
    assert len(train_accuracies) == len(K_VALUES) and len(val_accuracies) == len(K_VALUES) and len(val_recalls) == len(K_VALUES), (
        "❌ Il faut une valeur par k (9) dans chacune des trois listes : un append par liste à chaque tour de boucle."
    )
    assert np.allclose(train_accuracies, train, atol=1e-6), "❌ train_accuracies : à chaque tour, l'accuracy du modèle sur les données d'entraînement (pas la validation)."
    assert np.allclose(val_accuracies, val, atol=1e-6), "❌ val_accuracies : à chaque tour, l'accuracy du modèle sur la validation. Le modèle est-il bien normalisé, avec k voisins ?"
    assert np.allclose(val_recalls, rec, atol=1e-6), "❌ val_recalls : à chaque tour, le recall du modèle sur la validation (recall_score, la vérité en premier)."
    assert best_k is not ..., "❌ Remplacez les ... de best_k."
    assert int(best_k) == K_VALUES[int(np.argmax(val))], "❌ best_k : la valeur de k (pas sa position dans la liste) qui donne la meilleure accuracy de validation."
