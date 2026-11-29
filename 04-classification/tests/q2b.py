from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q2b"


@test_case(points=1, success_message="✅ Les deux accuracy sont justes.")
def test_knn(raw_accuracy, scaled_accuracy):
    from sklearn.metrics import accuracy_score
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X_train, X_val, X_test, y_train, y_val, y_test = ct._split_failures()
    raw = accuracy_score(y_val, KNeighborsClassifier(5).fit(X_train, y_train).predict(X_val))
    norm = accuracy_score(y_val, make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(X_train, y_train).predict(X_val))
    assert raw_accuracy is not ... and scaled_accuracy is not ..., "❌ Remplacez les ... des deux accuracy."
    assert abs(float(raw_accuracy) - raw) < 1e-6, "❌ raw_accuracy : l'accuracy de knn_raw sur la validation. A-t-il bien été entraîné sur X_train, avec 5 voisins ?"
    assert abs(float(scaled_accuracy) - norm) < 1e-6, (
        "❌ scaled_accuracy : knn_scaled enchaîne StandardScaler et un k-NN à 5 voisins ; entraînez-le, puis mesurez son accuracy sur la validation."
    )


@test_case(points=1, success_message="✅ Les écarts-types sont justes : comparez-les d'une colonne à l'autre.")
def test_spreads(spreads):
    import numpy as np

    X_train, X_val, X_test, y_train, y_val, y_test = ct._split_failures()
    assert spreads is not ..., "❌ Remplacez les ... de spreads."
    assert len(spreads) == X_train.shape[1], "❌ spreads : un écart-type par colonne de X_train, avec la méthode .std()."
    assert np.allclose(np.asarray(spreads, dtype=float), X_train.std().to_numpy(), rtol=1e-3), (
        "❌ spreads : l'écart-type de chaque colonne de X_train (X_train.std()), sur l'entraînement et pas sur tout df."
    )


@test_case(points=1, success_message="✅ La vitesse se compte en centaines de tours par minute : sans normalisation, elle écrase le couple et les températures.")
def test_dominant(dominant_variable):
    answer = str(dominant_variable).strip().lower()
    assert answer in {"type", "temp_air", "temp_process", "vitesse", "couple", "usure"}, (
        "❌ Écrivez le nom exact d'une colonne entre guillemets, par exemple \"couple\"."
    )
    assert answer != "usure", "❌ Presque : l'usure varie de 0 à 250. Regardez quelle colonne a les plus gros écarts entre deux cycles."
    assert answer == "vitesse", "❌ Regardez spreads : quelle colonne a le plus grand écart-type ?"
