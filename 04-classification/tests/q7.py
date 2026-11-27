from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q7"


def _cost(true, predicted):
    from sklearn.metrics import confusion_matrix

    tn, fp, fn, tp = confusion_matrix(true, predicted).ravel()
    return 10_000 * fn + 500 * fp


@test_case(points=1, success_message="✅ Les coûts sont justes : le directeur a maintenant un chiffre en euros pour décider.")
def test_costs(baseline_cost, knn_cost, tree_cost, cheapest_model):
    import numpy as np
    from sklearn.metrics import accuracy_score
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    X_train, X_val, X_test, y_train, y_val, y_test = ct._split_failures()
    ref = _cost(y_val, np.zeros(len(y_val), dtype=int))
    assert ... not in (baseline_cost, knn_cost, tree_cost), "❌ Complétez la fonction cost (elle doit renvoyer un nombre) et les trois coûts."
    if abs(float(baseline_cost) - (500 * y_val.sum())) < 1:
        raise AssertionError("❌ Les coûts sont inversés : une panne ratée (fn) coûte 10 000 €, une fausse alerte (fp) 500 €.")
    assert abs(float(baseline_cost) - ref) < 1, "❌ cost : chaque panne ratée coûte 10 000 € et chaque fausse alerte 500 €. Que doit renvoyer la fonction ?"
    ks = [1, 3, 5, 7, 9, 15, 25, 51, 101]
    acc = [accuracy_score(y_val, make_pipeline(StandardScaler(), KNeighborsClassifier(k)).fit(X_train, y_train).predict(X_val)) for k in ks]
    k = ks[int(np.argmax(acc))]
    knn = _cost(y_val, make_pipeline(StandardScaler(), KNeighborsClassifier(k)).fit(X_train, y_train).predict(X_val))
    acc_a = [accuracy_score(y_val, DecisionTreeClassifier(max_depth=d, random_state=0).fit(X_train, y_train).predict(X_val)) for d in range(1, 16)]
    d = int(np.argmax(acc_a)) + 1
    tree = _cost(y_val, DecisionTreeClassifier(max_depth=d, random_state=0).fit(X_train, y_train).predict(X_val))
    assert abs(float(knn_cost) - knn) < 1, "❌ knn_cost : le coût des prédictions de chosen_knn sur la validation. chosen_knn est-il bien le k-NN normalisé avec best_k, entraîné sur l'entraînement ?"
    assert abs(float(tree_cost) - tree) < 1, "❌ tree_cost : le coût des prédictions de chosen_tree sur la validation."
    names = {"reference": ref, "knn": knn, "arbre": tree}
    expected = min(names, key=names.get)
    answer = str(cheapest_model).strip().lower().replace("é", "e")
    assert answer in names, "❌ cheapest_model : écrivez \"reference\", \"knn\" ou \"arbre\"."
    assert answer == expected, "❌ cheapest_model : comparez les trois coûts affichés et choisissez le plus petit."
