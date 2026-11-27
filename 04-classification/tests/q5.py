from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q5"


@test_case(points=1, success_message="✅ L'entraînement tend vers 100 %, la validation plafonne : au-delà, l'arbre apprend par cœur.")
def test_depth(tree_train_accuracies, tree_val_accuracies, best_depth):
    import numpy as np
    from sklearn.metrics import accuracy_score
    from sklearn.tree import DecisionTreeClassifier

    X_train, X_val, X_test, y_train, y_val, y_test = ct._split_failures()
    train, val = [], []
    for d in range(1, 16):
        m = DecisionTreeClassifier(max_depth=d, random_state=0).fit(X_train, y_train)
        train.append(accuracy_score(y_train, m.predict(X_train)))
        val.append(accuracy_score(y_val, m.predict(X_val)))
    assert len(tree_train_accuracies) == 15 and len(tree_val_accuracies) == 15, "❌ Il faut 15 valeurs dans chaque liste."
    assert np.allclose(tree_train_accuracies, train, atol=1e-6), "❌ tree_train_accuracies : à chaque tour, l'accuracy de l'arbre sur les données d'entraînement."
    assert np.allclose(tree_val_accuracies, val, atol=1e-6), "❌ tree_val_accuracies : à chaque tour, l'accuracy de l'arbre sur la validation. Avez-vous bien mis max_depth=depth et random_state=0 ?"
    assert best_depth is not ..., "❌ Remplacez les ... de best_depth."
    assert int(best_depth) == int(np.argmax(val)) + 1, (
        "❌ best_depth : la profondeur qui donne la meilleure accuracy de validation. Attention, np.argmax donne une position, pas une profondeur."
    )
