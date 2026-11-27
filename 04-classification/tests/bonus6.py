from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "bonus6"


@test_case(points=1, success_message="✅ Bonus 6 réussi : la connaissance du métier fait mieux que les réglages d'algorithme.")
def test_bonus6(predictions_bonus):
    import numpy as np
    from sklearn.metrics import f1_score

    X_train, X_val, X_test, y_train, y_val, y_test = ct._split_failures()
    assert predictions_bonus is not ..., "❌ Remplacez les ... de predictions_bonus."
    pred = np.asarray(predictions_bonus).ravel()
    assert len(pred) == len(y_val), f"❌ Il faut une prédiction par cycle de X_val ({len(y_val)}), vous en avez {len(pred)}."
    assert set(np.unique(pred)) <= {0, 1}, "❌ Les prédictions doivent valoir 0 ou 1 (utilisez predict, pas predict_proba)."
    f1 = f1_score(y_val.to_numpy(), pred.astype(int))
    assert f1 >= 0.80, f"❌ F1-score = {f1:.2f}, il faut atteindre 0,80. Lisez les indices un par un."
