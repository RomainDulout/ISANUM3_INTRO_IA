from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q6"


@test_case(points=1, success_message="✅ Trois jeux de 60, 20 et 20 %, sans aucun diamant en commun.")
def test_split(training_60, validation_20, test_20):
    df = ct.load_clean_diamonds()
    n = len(df)
    sets = {"training_60": training_60, "validation_20": validation_20, "test_20": test_20}
    for label, data in sets.items():
        assert data is not ..., f"❌ Remplacez les ... de {label}."
        assert hasattr(data, "index") and list(data.columns) == list(df.columns), (
            f"❌ {label} doit être un DataFrame avec toutes les colonnes de df : découpez df lui-même."
        )
    assert abs(len(training_60) - 0.6 * n) <= 2, "❌ training_60 doit contenir 60 % des diamants : test_size=0.4 au premier appel."
    assert abs(len(validation_20) - 0.2 * n) <= 2 and abs(len(test_20) - 0.2 * n) <= 2, (
        "❌ validation_20 et test_20 doivent contenir chacun 20 % des diamants : le second appel coupe les 40 % restants en deux (test_size=0.5)."
    )
    a, b, c = set(training_60.index), set(validation_20.index), set(test_20.index)
    assert not (a & b) and not (a & c) and not (b & c), "❌ Des diamants sont dans deux jeux à la fois : le second appel doit découper rest_40, pas df."
    assert a | b | c == set(df.index), "❌ Des diamants manquent : les trois jeux réunis doivent redonner tout df."


@test_case(points=1, success_message="✅ Avec 3 000 diamants, même le degré 12 reste raisonnable : plus de données, moins de surapprentissage.")
def test_large(training_60, validation_20, validation_errors_60, chosen_degree_60):
    import warnings

    import numpy as np
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures

    expected = []
    for degree in range(1, 13):
        model = make_pipeline(MinMaxScaler((-1, 1)), PolynomialFeatures(degree), LinearRegression())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(training_60[["carat"]], training_60["price"])
        expected.append(mean_absolute_error(validation_20["price"], model.predict(validation_20[["carat"]])))
    assert len(validation_errors_60) == 12, "❌ Il faut 12 erreurs de validation, une par degré de 1 à 12."
    assert np.allclose(validation_errors_60, expected, rtol=0.01, atol=1), (
        "❌ validation_errors_60 : entraînez sur training_60[[\"carat\"]] et training_60[\"price\"], "
        "puis mesurez la MAE sur validation_20 (pas sur test_20)."
    )
    assert chosen_degree_60 is not ..., "❌ Remplacez les ... de chosen_degree_60."
    assert int(chosen_degree_60) == int(np.argmin(expected)) + 1, "❌ chosen_degree_60 : le degré (pas la position) de la plus petite erreur de validation."
