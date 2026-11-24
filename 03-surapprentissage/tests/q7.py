from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q7"


def _expected(alpha):
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures

    training, validation, test = ct._small_sets()
    regression = LinearRegression() if alpha == 0 else Ridge(alpha=len(training) * alpha)
    model = make_pipeline(MinMaxScaler((-1, 1)), PolynomialFeatures(2), regression)
    model.fit(training[["carat"]], training["price"])
    return model[-1].coef_[1], model[-1].coef_[2], model[-1].intercept_


def _close(values, expected):
    return all(abs(float(v) - e) <= 0.01 * abs(e) + 5 for v, e in zip(values, expected))


@test_case(points=1, success_message="✅ La pénalité Ridge rapproche a1 et a2 de 0 : la parabole s'aplatit.")
def test_ridge_loop(a1_ridge, a2_ridge, b_ridge):
    import numpy as np

    values = [a1_ridge, a2_ridge, b_ridge]
    assert np.all(np.isfinite(np.asarray(values, dtype=float))), "❌ Un paramètre vaut inf ou nan : la descente a divergé."
    assert not _close(values, _expected(0)), (
        "❌ Vous retrouvez la parabole sans Ridge : ajoutez la dérivée de la pénalité, 2 × alpha × a1 (et de même pour a2)."
    )
    assert _close(values, _expected(0.1)), (
        "❌ La descente n'arrive pas au minimum de J avec Ridge. Les dérivées par rapport à a1 et a2 gagnent "
        "2 × alpha × a1 et 2 × alpha × a2 ; celle par rapport à b ne change pas (b n'est pas pénalisé)."
    )


@test_case(points=1, success_message="✅ ridge_descent fonctionne pour toutes les valeurs d'alpha, et alpha = 0 redonne l'exercice 1.")
def test_ridge_function(ridge_descent):
    result = ridge_descent(0.1)
    assert result is not None and len(result) == 3, "❌ ridge_descent doit renvoyer trois nombres : return a1, a2, b."
    assert _close(result, _expected(0.1)), "❌ ridge_descent(0.1) doit redonner a1_ridge, a2_ridge et b_ridge."
    assert _close(ridge_descent(0), _expected(0)), "❌ ridge_descent(0) doit redonner la parabole sans Ridge de l'exercice 1."
    assert _close(ridge_descent(1), _expected(1)), (
        "❌ ridge_descent(1) n'est pas juste : utilisez bien l'argument alpha de la fonction, et non une valeur écrite en dur."
    )
