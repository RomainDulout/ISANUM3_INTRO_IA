from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q8b"


@test_case(points=1, success_message="✅ Juste. La forêt bat-elle votre arbre, en F1-score et en coût ? Et quelle variable ressort en tête ?")
def test_forest(f1_forest, forest_cost, most_important_variable):
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import confusion_matrix, f1_score

    X_train, X_val, X_test, y_train, y_val, y_test = ct._split_failures()
    forest = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_train, y_train)
    assert f1_forest is not ..., "❌ Remplacez les ... de f1_forest."
    assert abs(float(f1_forest) - f1_score(y_val, forest.predict(X_val))) < 1e-6, (
        "❌ f1_forest : entraînez forest sur l'entraînement, puis mesurez son F1-score sur la validation, comme pour l'arbre."
    )
    tn, fp, fn, tp = confusion_matrix(y_val, forest.predict(X_val)).ravel()
    assert forest_cost is not ..., "❌ Remplacez les ... de forest_cost."
    assert abs(float(forest_cost) - (10_000 * fn + 500 * fp)) < 1, "❌ forest_cost : votre fonction cost de l'exercice 7, sur la vérité de la validation et les prédictions de forest."
    expected = pd.Series(forest.feature_importances_, index=X_train.columns).idxmax()
    assert str(most_important_variable).strip() == expected, (
        "❌ most_important_variable : forest.feature_importances_ donne une importance par colonne, dans l'ordre de variables. Quelle colonne a la plus grande ?"
    )
