from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q9"


def _cost(true, predicted):
    from sklearn.metrics import confusion_matrix
    tn, fp, fn, tp = confusion_matrix(true, predicted).ravel()
    return 10_000 * fn + 500 * fp


@test_case(points=1, success_message="✅ Le meilleur seuil est bien en dessous de 0,5 : une panne ratée coûte 20 fois plus cher qu'une fausse alerte.")
def test_threshold(probas, costs, best_threshold, threshold_cost):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    X_train, X_val, X_test, y_train, y_val, y_test = ct._split_failures()
    expected_probas = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_train, y_train).predict_proba(X_val)[:, 1]
    assert probas is not ..., "❌ Remplacez les ... de probas."
    p = np.asarray(probas, dtype=float)
    if p.ndim == 2:
        raise AssertionError("❌ probas : predict_proba renvoie deux colonnes ; gardez la seconde, la probabilité de panne, avec [:, 1].")
    assert len(p) == len(y_val), f"❌ probas : il faut une probabilité par cycle de X_val ({len(y_val)}), vous en avez {len(p)}."
    if np.allclose(p, 1 - expected_probas, atol=1e-6):
        raise AssertionError("❌ probas : vous avez pris la probabilité d'être OK (colonne 0). La panne est la colonne 1.")
    assert np.allclose(p, expected_probas, atol=1e-6), "❌ probas : les probabilités de panne de forest (celle de l'exercice 8) sur X_val."
    thresholds = np.arange(0.05, 0.95, 0.05)
    expected_costs = [_cost(y_val, (expected_probas >= s).astype(int)) for s in thresholds]
    assert len(costs) == len(thresholds), (
        f"❌ costs : il faut un coût par seuil ({len(thresholds)}), vous en avez {len(costs)}. Un append à chaque tour de boucle."
    )
    assert np.allclose(np.asarray(costs, dtype=float), expected_costs, atol=1), (
        "❌ costs : à chaque tour, les prédictions (probas >= threshold).astype(int), puis leur coût avec votre fonction cost (la vérité en premier)."
    )
    assert best_threshold is not ... and threshold_cost is not ..., "❌ Remplacez les ... de best_threshold et threshold_cost."
    best = int(np.argmin(expected_costs))
    assert abs(float(best_threshold) - thresholds[best]) < 1e-6, (
        "❌ best_threshold : le seuil (pas sa position dans la liste) qui donne le plus petit coût. np.argmin donne une position."
    )
    assert abs(float(threshold_cost) - expected_costs[best]) < 1, "❌ threshold_cost : le coût obtenu avec best_threshold, le plus petit de costs."
