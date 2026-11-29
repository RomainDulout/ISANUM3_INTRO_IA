import hashlib

from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "bonus1"

EXPECTED_HASH = "df7e70e5021544f4834bbee64a9e3789febc4be81470df629cad6ddb03320a5c"


def _cost(true, predicted):
    from sklearn.metrics import confusion_matrix

    tn, fp, fn, tp = confusion_matrix(true, predicted).ravel()
    return 10_000 * fn + 500 * fp


@test_case(points=1, success_message="✅ F1-score et coût justes : la Logistic Regression coûte bien plus cher que l'arbre sur ces pannes.")
def test_logistic(f1_logistic, logistic_cost):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X_train, X_val, X_test, y_train, y_val, y_test = ct._split_failures()
    pred = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, y_train).predict(X_val)
    assert f1_logistic is not ... and logistic_cost is not ..., "❌ Remplacez les ... de f1_logistic et logistic_cost."
    assert abs(float(f1_logistic) - f1_score(y_val, pred)) < 1e-6, (
        "❌ f1_logistic : logistic enchaîne StandardScaler et LogisticRegression ; entraînez-le, puis mesurez son F1-score sur la validation."
    )
    assert abs(float(logistic_cost) - _cost(y_val, pred)) < 1, "❌ logistic_cost : utilisez votre fonction cost de l'exercice 7 sur les prédictions de logistic."


def _logistic():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X_train, X_val, X_test, y_train, y_val, y_test = ct._split_failures()
    return make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, y_train), X_val


@test_case(points=1, success_message="✅ Vous retrouvez predict_proba : le modèle n'est qu'une somme pondérée passée dans la sigmoïde.")
def test_by_hand(w, b, scores, own_probas):
    import numpy as np

    model, X_val = _logistic()
    assert w is not ... and b is not ..., "❌ Remplacez les ... de w et b."
    assert np.allclose(np.ravel(w), model[-1].coef_[0], rtol=1e-4), "❌ w : les poids sont dans logistic[-1].coef_, un tableau dont il faut prendre le premier élément ([0])."
    assert np.isclose(float(np.ravel(b)[0]), model[-1].intercept_[0], rtol=1e-4), "❌ b : la constante est dans logistic[-1].intercept_, prenez son premier élément ([0])."
    expected_scores = model[0].transform(X_val) @ model[-1].coef_[0] + model[-1].intercept_[0]
    assert scores is not ..., "❌ Remplacez les ... de scores."
    assert np.allclose(np.ravel(scores), expected_scores, atol=1e-4), "❌ scores : X_val_scaled @ w, puis ajoutez b."
    assert own_probas is not ..., "❌ Remplacez les ... de own_probas."
    assert np.allclose(np.ravel(own_probas), model.predict_proba(X_val)[:, 1], atol=1e-4), "❌ own_probas : 1 / (1 + np.exp(-scores))."


@test_case(points=1, success_message="✅ Juste. Un poids se compare aux autres parce que les variables ont été normalisées.")
def test_strongest(strongest_variable):
    import numpy as np

    model, X_val = _logistic()
    expected = X_val.columns[int(np.argmax(np.abs(model[-1].coef_[0])))]
    answer = str(strongest_variable).strip()
    assert answer in set(X_val.columns), "❌ Écrivez le nom exact d'une colonne entre guillemets."
    assert answer == expected, "❌ Regardez la longueur des barres, à gauche comme à droite : c'est la valeur absolue du poids qui compte."


@test_case(points=1, success_message="✅ Juste : une frontière droite ne sait pas dire « trop fort ou trop faible ». Les réseaux de neurones de la séance 7 empilent des neurones pour courber la frontière.")
def test_question(answer_logistic):
    answer = str(answer_logistic).strip().upper()
    assert answer in {"A", "B", "C", "D"}, "❌ Répondez par une lettre entre guillemets : \"A\", \"B\", \"C\" ou \"D\"."
    assert answer != "A", "❌ 6 000 cycles, c'est largement assez pour estimer sept poids."
    assert answer != "C", "❌ La normalisation change seulement l'échelle des variables : elle n'efface aucune information."
    assert answer != "D", "❌ Elle prédit bien une catégorie, en coupant la probabilité à 0,5 : le problème est la forme de sa frontière."
    assert hashlib.sha256(answer.encode()).hexdigest() == EXPECTED_HASH, "❌ Relisez les propositions."
