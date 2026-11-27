from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q6b"


@test_case(points=1, success_message="✅ Matrice et métriques justes : voilà ce que vaut vraiment votre arbre.")
def test_arbre(matrix, recall_tree, precision_tree, f1_tree):
    import numpy as np
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
    from sklearn.tree import DecisionTreeClassifier

    X_train, X_val, X_test, y_train, y_val, y_test = ct._split_failures()
    val = [accuracy_score(y_val, DecisionTreeClassifier(max_depth=d, random_state=0).fit(X_train, y_train).predict(X_val))
           for d in range(1, 16)]
    d = int(np.argmax(val)) + 1
    pred = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X_train, y_train).predict(X_val)
    assert matrix is not ..., "❌ Remplacez les ... de matrix."
    expected = confusion_matrix(y_val, pred)
    if np.array_equal(np.asarray(matrix), expected.T):
        raise AssertionError("❌ matrix est transposée : donnez la vérité en premier, les prédictions ensuite.")
    assert np.array_equal(np.asarray(matrix), expected), "❌ matrix : la matrice de confusion de l'arbre sur la validation, à partir de predictions_tree."
    assert abs(float(recall_tree) - recall_score(y_val, pred)) < 1e-6, "❌ recall_tree : le recall de l'arbre sur la validation (la vérité en premier)."
    assert abs(float(precision_tree) - precision_score(y_val, pred)) < 1e-6, "❌ precision_tree : la precision de l'arbre sur la validation (la vérité en premier)."
    assert abs(float(f1_tree) - f1_score(y_val, pred)) < 1e-6, "❌ f1_tree : le F1-score de l'arbre sur la validation."
