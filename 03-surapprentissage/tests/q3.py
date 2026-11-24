from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q3"


def _expected():
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures

    training, validation, test = ct._small_sets()
    xs = pd.DataFrame({"carat": np.linspace(training["carat"].min(), training["carat"].max(), 300)})
    curves, train_errors, test_errors = [], [], []
    for degree in [1, 3, 12]:
        model = make_pipeline(MinMaxScaler((-1, 1)), PolynomialFeatures(degree), LinearRegression())
        model.fit(training[["carat"]], training["price"])
        curves.append(model.predict(xs))
        train_errors.append(mean_absolute_error(training["price"], model.predict(training[["carat"]])))
        test_errors.append(mean_absolute_error(test["price"], model.predict(test[["carat"]])))
    return np.array(curves), train_errors, test_errors


@test_case(points=1, success_message="✅ Trois courbes, et leurs erreurs sous les yeux : le degré 12 colle aux points mais rate le test.")
def test_curves(curves, shown_train_errors, shown_test_errors):
    import numpy as np

    expected_curves, expected_train, expected_test = _expected()
    assert len(curves) == 3, "❌ curves doit contenir 3 courbes, une par degré : un append à chaque tour de boucle."
    values = np.asarray(curves, dtype=float)
    assert values.shape == (3, 300), "❌ Chaque courbe contient les 300 prix prédits pour xs : model.predict(xs)."
    assert np.allclose(values, expected_curves, rtol=0.01, atol=1), (
        "❌ curves : pour chaque degré, model = polynomial_model(degree).fit(X_training, y_training), puis model.predict(xs)."
    )
    assert len(shown_train_errors) == 3 and len(shown_test_errors) == 3, "❌ Il faut 3 erreurs dans chaque liste, une par degré."
    assert np.allclose(shown_train_errors, expected_train, rtol=0.01, atol=1), (
        "❌ shown_train_errors : la MAE d'entraînement des degrés 1, 3 et 12 (train_errors[0], train_errors[2], train_errors[11])."
    )
    assert np.allclose(shown_test_errors, expected_test, rtol=0.01, atol=1), (
        "❌ shown_test_errors : la MAE de test des degrés 1, 3 et 12."
    )
