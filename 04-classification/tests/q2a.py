from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q2a"


@test_case(points=1, success_message="✅ Votre k-NN fonctionne : il fait les mêmes prédictions que celui de scikit-learn.")
def test_own_knn(own_predictions, own_accuracy):
    import numpy as np
    from sklearn.metrics import accuracy_score
    from sklearn.neighbors import KNeighborsClassifier

    X_train, X_val, X_test, y_train, y_val, y_test = ct._split_failures()
    assert own_predictions is not ... and own_accuracy is not ..., "❌ Remplacez les ... de own_predictions et own_accuracy."
    pred = np.asarray(own_predictions).ravel()
    assert len(pred) == len(y_val), (
        f"❌ own_predictions : il faut une prédiction par cycle de la validation ({len(y_val)}), vous en avez {len(pred)}."
    )
    assert set(np.unique(pred)) <= {0, 1}, "❌ own_predictions : chaque prédiction doit valoir 0 ou 1 (la classe majoritaire des voisins)."
    expected = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train).predict(X_val)
    agreement = (pred.astype(int) == expected).mean()
    assert agreement >= 0.99, (
        f"❌ Votre k-NN est d'accord avec celui de scikit-learn sur {agreement:.0%} des cycles seulement. "
        "Vérifiez la distance (racine de la somme des carrés des écarts), que vous gardez les k plus PETITES distances, "
        "puis que vous prenez la classe majoritaire de leurs réponses, avec k = 5."
    )
    assert abs(float(own_accuracy) - accuracy_score(y_val, pred.astype(int))) < 1e-6, (
        "❌ own_accuracy : l'accuracy de own_predictions sur la validation (accuracy_score, la vérité en premier)."
    )
