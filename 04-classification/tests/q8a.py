from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q8a"


@test_case(points=1, success_message="✅ Votre forêt vote : comparez son F1-score à celui d'un seul de ses arbres.")
def test_own_forest(own_trees, own_forest_predictions, f1_own_forest):
    import numpy as np
    from sklearn.metrics import f1_score
    from sklearn.tree import DecisionTreeClassifier

    X_train, X_val, X_test, y_train, y_val, y_test = ct._split_failures()
    assert len(own_trees) == 50, f"❌ own_trees doit contenir 50 arbres (un append à chaque tour), il en contient {len(own_trees)}."
    assert all(isinstance(t, DecisionTreeClassifier) for t in own_trees), "❌ own_trees ne doit contenir que des DecisionTreeClassifier."
    assert all(hasattr(t, "tree_") for t in own_trees), "❌ Certains arbres de own_trees ne sont pas entraînés (fit)."
    assert all(t.max_features == "sqrt" for t in own_trees), "❌ Chaque arbre doit être créé avec max_features=\"sqrt\"."
    assert own_forest_predictions is not ... and f1_own_forest is not ..., "❌ Remplacez les ... de own_forest_predictions et f1_own_forest."
    pred = np.asarray(own_forest_predictions).ravel()
    assert len(pred) == len(y_val), f"❌ own_forest_predictions : il faut une prédiction par cycle de X_val ({len(y_val)}), vous en avez {len(pred)}."
    assert set(np.unique(pred)) <= {0, 1}, (
        "❌ own_forest_predictions doit valoir 0 ou 1. La moyenne des votes donne une part d'arbres : comparez-la à 0,5."
    )
    votes = np.mean([t.predict(X_val) for t in own_trees], axis=0)
    expected = (votes >= 0.5).astype(int)
    agreement = (pred.astype(int) == expected).mean()
    assert agreement >= 0.99, (
        "❌ own_forest_predictions : pour chaque cycle, la forêt prédit panne si au moins la moitié des arbres de own_trees disent panne."
    )
    assert abs(float(f1_own_forest) - f1_score(y_val, pred.astype(int))) < 1e-6, (
        "❌ f1_own_forest : le F1-score de own_forest_predictions sur la validation (la vérité en premier)."
    )
    sizes = {int(t.tree_.n_node_samples[0]) for t in own_trees}
    assert sizes == {len(X_train)}, f"❌ Chaque arbre doit être entraîné sur len(X_train) = {len(X_train)} cycles tirés avec remise."
    assert len({tuple(t.predict(X_val[:200])) for t in own_trees[:10]}) > 1, (
        "❌ Vos arbres font tous les mêmes prédictions : chaque arbre doit avoir son propre tirage (un nouveau tirage à chaque tour)."
    )
