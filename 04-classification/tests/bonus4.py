from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "bonus4"


@test_case(points=1, success_message="✅ Le meilleur seuil est bien en dessous de 0,5 : une panne coûte 20 fois plus cher qu'une fausse alerte.")
def test_threshold(auc_forest, best_threshold):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import confusion_matrix, roc_auc_score

    X_train, X_val, X_test, y_train, y_val, y_test = ct._split_failures()
    probas = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_train, y_train).predict_proba(X_val)[:, 1]
    assert auc_forest is not ... and best_threshold is not ..., "❌ Remplacez les ... des deux variables."
    assert abs(float(auc_forest) - roc_auc_score(y_val, probas)) < 1e-6, "❌ auc_forest : roc_auc_score compare la vérité aux probabilités de panne (la deuxième colonne de predict_proba), pas aux prédictions 0 ou 1."
    thresholds = np.arange(0.05, 0.95, 0.05)
    costs = []
    for s in thresholds:
        tn, fp, fn, tp = confusion_matrix(y_val, (probas >= s).astype(int)).ravel()
        costs.append(10_000 * fn + 500 * fp)
    assert abs(float(best_threshold) - thresholds[int(np.argmin(costs))]) < 1e-6, (
        "❌ best_threshold : rangez le coût de chaque seuil dans une liste, puis gardez le seuil qui donne le plus petit (même idée que best_k, avec un minimum)."
    )
