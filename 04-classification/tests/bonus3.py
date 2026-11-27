from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "bonus3"


@test_case(points=1, success_message="✅ Plus de pannes détectées, mais beaucoup plus de fausses alertes : tout dépend du coût de chacune.")
def test_balanced(recall_balanced, precision_balanced):
    from sklearn.metrics import precision_score, recall_score
    from sklearn.tree import DecisionTreeClassifier

    X_train, X_val, X_test, y_train, y_val, y_test = ct._split_failures()
    m = DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=0).fit(X_train, y_train)
    pred = m.predict(X_val)
    assert recall_balanced is not ... and precision_balanced is not ..., "❌ Remplacez les ... des deux variables."
    assert abs(float(recall_balanced) - recall_score(y_val, pred)) < 1e-6, (
        "❌ recall_balanced : vérifiez les trois réglages de l'arbre (profondeur 8, class_weight, random_state=0) et qu'il est entraîné sur l'entraînement."
    )
    assert abs(float(precision_balanced) - precision_score(y_val, pred)) < 1e-6, "❌ precision_balanced : la precision de l'arbre équilibré, sur la validation."
