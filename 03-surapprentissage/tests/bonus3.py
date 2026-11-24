from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "bonus3"


@test_case(points=0, success_message="✅ Au moins trois idées comparées sur la validation.")
def test_ideas(idea_errors):
    import numpy as np

    assert isinstance(idea_errors, dict), "❌ idea_errors doit être un dictionnaire : idea_errors[\"nom de l'idée\"] = sa MAE de validation."
    assert len(idea_errors) >= 3, "❌ Comparez au moins trois idées sur la validation, une entrée de idea_errors par idée."
    assert all(np.isfinite(float(v)) and float(v) > 0 for v in idea_errors.values()), "❌ Chaque valeur de idea_errors est une MAE positive."


@test_case(points=1, success_message="✅ Bonus 3 réussi : l'erreur est divisée par deux, et le test n'a servi qu'une fois.")
def test_bonus3(predictions_bonus3):
    import numpy as np
    from sklearn.linear_model import LinearRegression

    X_train, X_test, y_train, y_test = ct._split_diamonds()
    mae_multiple = np.mean(np.abs(y_test - LinearRegression().fit(X_train, y_train).predict(X_test)))
    assert predictions_bonus3 is not ..., "❌ Remplacez les ... de predictions_bonus3."
    pred = np.asarray(predictions_bonus3, dtype=float).ravel()
    assert len(pred) == len(y_test), f"❌ Il faut une prédiction par diamant de X_test2 ({len(y_test)}), vous en avez {len(pred)}."
    assert np.all(np.isfinite(pred)), "❌ Certaines prédictions valent inf ou nan."
    assert np.median(pred) > 100, "❌ Vos prédictions ne sont pas en dollars : si vous avez prédit log(prix), repassez en dollars avec np.exp."
    mae = np.mean(np.abs(y_test.to_numpy() - pred))
    assert mae <= mae_multiple / 2, f"❌ MAE = {mae:.0f} $, il faut descendre à {mae_multiple / 2:.0f} $."
