from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "bonus2"


@test_case(points=1, success_message="✅ Cinq évaluations au lieu d'une : le score est plus fiable, et on voit sa variabilité.")
def test_cv(mae_per_fold, mae_cv):
    import numpy as np
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import cross_val_score

    X_train, X_test, y_train, y_test = ct._split_diamonds()
    expected = -cross_val_score(LinearRegression(), X_train, y_train, cv=5, scoring="neg_mean_absolute_error")
    assert mae_per_fold is not ... and mae_cv is not ..., "❌ Remplacez les ... de mae_per_fold et mae_cv."
    fold = np.asarray(mae_per_fold, dtype=float)
    assert len(fold) == 5, "❌ mae_per_fold doit contenir 5 valeurs, une par pli."
    assert np.all(fold > 0), "❌ Les MAE doivent être positives : reprenez l'opposé des scores, -scores."
    assert np.allclose(fold, expected, atol=1), "❌ mae_per_fold : -scores, avec scores calculé sur X_train et y_train."
    assert abs(float(mae_cv) - expected.mean()) < 1, "❌ mae_cv : la moyenne des 5 MAE, mae_per_fold.mean()."
