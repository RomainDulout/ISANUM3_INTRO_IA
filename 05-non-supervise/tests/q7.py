from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q7"


@test_case(points=1, success_message="✅ 3 axes gardent plus de 80 % de l'information des 6 colonnes.")
def test_pca(explained_variance, n_components_80):
    import numpy as np
    from sklearn.decomposition import PCA

    expected = PCA().fit(ct._wholesale_scaled()).explained_variance_ratio_
    assert explained_variance is not ..., "❌ Remplacez les ... de explained_variance."
    v = np.asarray(explained_variance, dtype=float)
    assert v.shape == (6,), "❌ Il faut 6 parts de variance : l'attribut explained_variance_ratio_ de pca, entraînée sur X."
    assert np.allclose(v, expected, atol=1e-6), "❌ pca doit être entraînée sur X (les données préparées), pas sur spending."
    assert n_components_80 is not ..., "❌ Remplacez les ... de n_components_80."
    good = int(np.argmax(np.cumsum(expected) >= 0.8)) + 1
    assert int(n_components_80) != good - 1, "❌ Avec ce nombre d'axes, on n'atteint pas encore 0,80 : calculez np.cumsum(explained_variance)."
    assert int(n_components_80) == good, "❌ Calculez np.cumsum(explained_variance) : à partir de combien d'axes dépasse-t-on 0,80 ?"
