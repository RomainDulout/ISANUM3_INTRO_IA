from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q8"
ALPHAS = [0.0001, 0.001, 0.01, 0.1, 1, 10]


def _model(degree, alpha=None):
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures

    regression = LinearRegression() if alpha is None else Ridge(alpha=alpha)
    return make_pipeline(MinMaxScaler((-1, 1)), PolynomialFeatures(degree), regression)


def _errors(dataset, alpha=None, degrees=range(1, 13)):
    import warnings

    from sklearn.metrics import mean_absolute_error

    training, validation, test = ct._small_sets()
    target = {"train": training, "validation": validation, "test": test}[dataset]
    results = []
    for degree in degrees:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = _model(degree, alpha).fit(training[["carat"]], training["price"])
        results.append(mean_absolute_error(target["price"], m.predict(target[["carat"]])))
    return results


def _close(values, expected):
    import numpy as np

    values = np.asarray(values, dtype=float)
    return len(values) == len(expected) and np.allclose(values, expected, rtol=0.01, atol=1)


@test_case(points=1, success_message="✅ Avec Ridge, même un polynôme de degré 12 redevient raisonnable.")
def test_ridge(ridge_errors, best_alpha):
    import numpy as np

    expected_values = [_errors("validation", alpha=a, degrees=[12])[0] for a in ALPHAS]
    assert len(ridge_errors) == len(ALPHAS), "❌ Il faut une erreur par valeur d'alpha (6) : un append à chaque tour de boucle."
    assert _close(ridge_errors, expected_values), (
        "❌ ridge_errors : dans la boucle, model = polynomial_model(12, alpha=alpha).fit(X_training, y_training)."
    )
    assert best_alpha is not ..., "❌ Remplacez les ... de best_alpha."
    assert float(best_alpha) == ALPHAS[int(np.argmin(expected_values))], "❌ best_alpha : alphas[np.argmin(ridge_errors)]."
