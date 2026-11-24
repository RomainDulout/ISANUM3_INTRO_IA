from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "bonus1"


def _zeroed(alpha):
    from sklearn.linear_model import Lasso
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X_train, X_test, y_train, y_test = ct._split_diamonds()
    model = make_pipeline(StandardScaler(), Lasso(alpha=alpha)).fit(X_train, y_train)
    return set(X_train.columns[model[-1].coef_ == 0])


@test_case(points=1, success_message="✅ Le Lasso a fait le tri : des variables peu utiles, ou qui répètent ce que dit déjà le carat.")
def test_lasso(zeroed_variables):
    assert zeroed_variables is not ..., "❌ Remplacez les ... de zeroed_variables."
    assert set(zeroed_variables) == _zeroed(100), (
        "❌ zeroed_variables : entraînez d'abord le modèle sur X_train et y_train, puis gardez les noms des colonnes "
        "de X_train dont le coefficient (lasso_model[-1].coef_) vaut 0."
    )


@test_case(points=1, success_message="✅ Plus alpha est grand, plus le tri est sévère.")
def test_alphas(zeroed_by_alpha):
    assert set(zeroed_by_alpha) == {10, 100, 200}, "❌ zeroed_by_alpha doit avoir trois clés : 10, 100 et 200."
    for alpha in [10, 100, 200]:
        assert set(zeroed_by_alpha[alpha]) == _zeroed(alpha), (
            f"❌ zeroed_by_alpha[{alpha}] : entraînez make_pipeline(StandardScaler(), Lasso(alpha={alpha})) "
            "sur X_train et y_train, puis même méthode que pour zeroed_variables."
        )
