from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "bonus4"


@test_case(points=1, success_message="✅ La forêt classe mieux les cycles que l'arbre : son AUC est plus haute, quel que soit le seuil.")
def test_auc(auc_forest, auc_tree):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.tree import DecisionTreeClassifier
    X_train, X_val, X_test, y_train, y_val, y_test = ct._split_failures()
    probas = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_train, y_train).predict_proba(X_val)[:, 1]
    assert auc_forest is not ... and auc_tree is not ..., "❌ Remplacez les ... des deux variables."
    assert abs(float(auc_forest) - roc_auc_score(y_val, probas)) < 1e-6, (
        "❌ auc_forest : roc_auc_score compare la vérité aux probabilités de panne (probas, de l'exercice 9), pas aux prédictions 0 ou 1."
    )
    val = [accuracy_score(y_val, DecisionTreeClassifier(max_depth=d, random_state=0).fit(X_train, y_train).predict(X_val))
           for d in range(1, 16)]
    tree = DecisionTreeClassifier(max_depth=int(np.argmax(val)) + 1, random_state=0).fit(X_train, y_train)
    expected = roc_auc_score(y_val, tree.predict_proba(X_val)[:, 1])
    if abs(float(auc_tree) - roc_auc_score(y_val, tree.predict(X_val))) < 1e-6 and abs(float(auc_tree) - expected) > 1e-6:
        raise AssertionError("❌ auc_tree : utilisez les probabilités de chosen_tree (predict_proba, deuxième colonne), pas ses prédictions 0 ou 1.")
    assert abs(float(auc_tree) - expected) < 1e-6, "❌ auc_tree : roc_auc_score avec la vérité de la validation et les probabilités de panne de chosen_tree."
