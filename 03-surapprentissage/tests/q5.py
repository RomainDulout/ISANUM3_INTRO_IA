import hashlib

from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q5"
EXPECTED_HASH = "3f39d5c348e5b79d06e842c114e6cc571583bbf44e4b0ebfda1a01ec05745d43"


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


@test_case(points=1, success_message="✅ Le degré est choisi avec la validation, et le test n'a servi qu'une fois.")
def test_validation(validation_errors, chosen_degree, final_test_mae):
    import numpy as np
    from sklearn.metrics import mean_absolute_error

    expected_values = _errors("validation")
    assert len(validation_errors) == 12, "❌ Il faut 12 erreurs de validation : un append à chaque tour de boucle."
    assert _close(validation_errors, expected_values), (
        "❌ validation_errors : mean_absolute_error(y_validation, model.predict(X_validation))."
    )
    expected = int(np.argmin(expected_values)) + 1
    assert chosen_degree is not ..., "❌ Remplacez les ... de chosen_degree."
    assert int(chosen_degree) == expected, "❌ chosen_degree : degrees[np.argmin(validation_errors)]."
    training, validation, test = ct._small_sets()
    m = _model(expected).fit(training[["carat"]], training["price"])
    mae = mean_absolute_error(test["price"], m.predict(test[["carat"]]))
    assert final_test_mae is not ..., "❌ Remplacez les ... de final_test_mae."
    assert abs(float(final_test_mae) - mae) < 1, "❌ final_test_mae : mean_absolute_error(y_test, final_model.predict(X_test))."


@test_case(points=1, success_message="✅ Le test reste sous clé jusqu'au bout : c'est la seule façon d'annoncer un score honnête.")
def test_question(answer_validation):
    answer = str(answer_validation).strip().upper()
    assert answer in {"A", "B", "C", "D"}, "❌ Répondez par une lettre entre guillemets : \"A\", \"B\", \"C\" ou \"D\"."
    assert answer != "A", "❌ Le test contient ici des milliers de diamants : ce n'est pas une question de taille."
    assert answer != "B", "❌ Le test ressemble à l'entraînement, c'est voulu : le problème est ailleurs."
    assert answer != "C", "❌ Choisir sur le test peut aussi bien donner un degré trop faible : le problème, c'est l'erreur annoncée."
    assert hashlib.sha256(answer.encode()).hexdigest() == EXPECTED_HASH, "❌ Relisez les propositions."
