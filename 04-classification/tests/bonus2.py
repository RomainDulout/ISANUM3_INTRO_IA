from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "bonus2"


@test_case(points=1, success_message="✅ Des arbres qui corrigent les erreurs des précédents : souvent le meilleur choix sur des données en tableau.")
def test_boosting(f1_boosting):
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import f1_score

    X_train, X_val, X_test, y_train, y_val, y_test = ct._split_failures()
    boosting = GradientBoostingClassifier(random_state=0).fit(X_train, y_train)
    assert f1_boosting is not ..., "❌ Remplacez les ... de f1_boosting."
    assert abs(float(f1_boosting) - f1_score(y_val, boosting.predict(X_val))) < 1e-6, (
        "❌ f1_boosting : entraînez boosting sur l'entraînement, puis mesurez son F1-score sur la validation."
    )
