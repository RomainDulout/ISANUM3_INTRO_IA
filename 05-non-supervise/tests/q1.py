from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q1"


@test_case(points=1, success_message="✅ Le traiteur : quelques clients y dépensent des fortunes, la plupart presque rien.")
def test_skewness(most_skewed_variable):
    answer = str(most_skewed_variable).strip().lower()
    assert answer in set(ct.SPENDING), "❌ Écrivez le nom exact d'une colonne entre guillemets, par exemple \"frais\"."
    assert answer != "surgeles", "❌ Presque : les surgelés sont très asymétriques, mais une autre colonne l'est encore plus."
    assert answer == "traiteur", "❌ Regardez la plus grande valeur affichée par spending.skew()."


@test_case(points=1, success_message="✅ Log puis normalisation : chaque rayon compte autant, et les très gros clients n'écrasent plus rien.")
def test_preprocessing(log_spending, X):
    import numpy as np

    raw = ct.load_wholesale()[ct.SPENDING]
    assert log_spending is not ... and X is not ..., "❌ Remplacez les ... de log_spending et X."
    assert np.allclose(np.asarray(log_spending, dtype=float), np.log(raw.to_numpy(dtype=float))), (
        "❌ log_spending : np.log(spending)."
    )
    X = np.asarray(X, dtype=float)
    assert X.shape == (440, 6), "❌ X doit avoir 440 lignes et 6 colonnes : StandardScaler().fit_transform(log_spending)."
    assert np.allclose(X.mean(axis=0), 0, atol=1e-6) and np.allclose(X.std(axis=0), 1, atol=1e-3), (
        "❌ X n'est pas normalisé : utilisez StandardScaler().fit_transform(log_spending)."
    )
    assert np.allclose(X, ct._wholesale_scaled(), atol=1e-6), (
        "❌ X est normalisé, mais pas à partir de log_spending : StandardScaler().fit_transform(log_spending)."
    )
