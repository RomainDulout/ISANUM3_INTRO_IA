from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q2"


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


@test_case(points=1, success_message="✅ L'erreur d'entraînement baisse globalement… mais celle du test finit par exploser.")
def test_error_lists(train_errors, test_errors):
    assert len(train_errors) == 12 and len(test_errors) == 12, (
        "❌ Il faut 12 erreurs dans chaque liste, une par degré : un append par liste à chaque tour de boucle."
    )
    assert _close(train_errors, _errors("train")), (
        "❌ train_errors : mean_absolute_error(y_training, model.predict(X_training))."
    )
    assert _close(test_errors, _errors("test")), "❌ test_errors : mean_absolute_error(y_test, model.predict(X_test))."


@test_case(points=1, success_message="✅ C'est bien ce degré-là… mais avez-vous le droit de choisir avec le test ? Réponse à l'exercice 3.")
def test_best(best_degree):
    import numpy as np

    expected = int(np.argmin(_errors("test"))) + 1
    assert best_degree is not ..., "❌ Remplacez les ... de best_degree."
    assert int(best_degree) == expected, (
        "❌ best_degree : degrees[np.argmin(test_errors)]. Attention, np.argmin donne une position (à partir de 0), pas un degré."
    )
