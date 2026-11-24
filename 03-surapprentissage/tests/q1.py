from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q1"


def _expected():
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures

    training, validation, test = ct._small_sets()
    carat = training["carat"].to_numpy()
    x = 2 * (carat - carat.min()) / (carat.max() - carat.min()) - 1
    model = make_pipeline(MinMaxScaler((-1, 1)), PolynomialFeatures(2), LinearRegression())
    model.fit(training[["carat"]], training["price"])
    return x, (model[-1].coef_[1], model[-1].coef_[2], model[-1].intercept_)


def _close(value, expected):
    return abs(float(value) - expected) <= 0.01 * abs(expected) + 5


@test_case(points=1, success_message="✅ Le carat est bien ramené entre -1 et 1.")
def test_x(x, x2):
    import numpy as np

    expected, params = _expected()
    assert x is not ... and x2 is not ..., "❌ Remplacez les ... de x et x2."
    x = np.asarray(x, dtype=float).ravel()
    assert len(x) == 30, "❌ x doit contenir une valeur par diamant d'entraînement (30)."
    assert np.isclose(x.min(), -1) and np.isclose(x.max(), 1), (
        "❌ x doit aller de -1 (le plus léger) à 1 (le plus lourd) : 2 * (carat - carat.min()) / (carat.max() - carat.min()) - 1."
    )
    assert np.allclose(x, expected), "❌ x : appliquez la formule à carat, avec le min et le max des 30 carats."
    assert np.allclose(np.asarray(x2, dtype=float).ravel(), expected ** 2), "❌ x2 : le carré de x, x ** 2."


@test_case(points=1, success_message="✅ scikit-learn trouve la même parabole que votre descente de gradient.")
def test_sklearn(sk_a1, sk_a2, sk_b):
    expected, (a1, a2, b) = _expected()
    assert sk_a1 is not ... and sk_a2 is not ... and sk_b is not ..., "❌ Remplacez les ... de sk_a1, sk_a2 et sk_b."
    assert _close(sk_b, b), "❌ sk_b : l'ordonnée à l'origine de la régression, sk_model[-1].intercept_."
    assert _close(sk_a1, a1) and _close(sk_a2, a2), (
        "❌ sk_a1 et sk_a2 : les coefficients de x et de x², dans sk_model[-1].coef_. "
        "Le premier coefficient (position 0) est celui de la colonne de 1."
    )


@test_case(points=1, success_message="✅ Votre descente de gradient retrouve la parabole de scikit-learn : trois paramètres appris à la main.")
def test_descent(a1_gd, a2_gd, b_gd):
    import numpy as np

    expected, (a1, a2, b) = _expected()
    values = np.array([a1_gd, a2_gd, b_gd], dtype=float)
    assert np.all(np.isfinite(values)), (
        "❌ Un paramètre vaut inf ou nan : la descente a divergé. Gardez eta = 0.1, et vérifiez le signe "
        "de vos dérivées et le signe moins de la mise à jour."
    )
    assert np.all(values != 0), "❌ Un paramètre n'a pas bougé : mettez à jour a1, a2 et b à chaque itération."
    assert _close(b_gd, b), "❌ b n'arrive pas au bon endroit : vérifiez ∂J/∂b, la moyenne de -2 × (y - ŷ)."
    assert _close(a1_gd, a1) and _close(a2_gd, a2), (
        "❌ a1 ou a2 n'arrive pas au bon endroit. ∂J/∂a1 contient x_i, ∂J/∂a2 contient x_i² : "
        "avez-vous utilisé x (et pas carat) ? Faites-vous bien 3 000 itérations ?"
    )
