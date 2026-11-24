from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q9"


@test_case(points=1, success_message="✅ La cote fournisseur, c'est le prix divisé par le carat : le modèle avait la réponse sous les yeux.")
def test_leak(leak_column):
    assert str(leak_column).strip() == "cote_fournisseur", (
        "❌ leak_column : quelle colonne le collègue a-t-il ajoutée ? Regardez comment elle est calculée."
    )


@test_case(points=1, success_message="✅ C'est le niveau réel du modèle, celui qu'aura le bijoutier.")
def test_honest(honest_r2):
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score

    X_train, X_test, y_train, y_test = ct._split_diamonds()
    expected = r2_score(y_test, LinearRegression().fit(X_train, y_train).predict(X_test))
    assert honest_r2 is not ..., "❌ Remplacez les ... de honest_r2."
    assert float(honest_r2) < 0.95, (
        "❌ honest_r2 est encore trop beau : avez-vous bien retiré la colonne ? Xc_train.drop(columns=leak_column)."
    )
    assert abs(float(honest_r2) - expected) < 1e-3, (
        "❌ honest_r2 : entraînez sur Xc_train.drop(columns=leak_column) et yc_train, "
        "puis r2_score(yc_test, honest_model.predict(Xc_test.drop(columns=leak_column)))."
    )
