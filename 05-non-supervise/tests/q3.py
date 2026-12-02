from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q3"


def _sizes(data, k=3):
    import numpy as np
    from sklearn.cluster import KMeans

    return sorted(np.bincount(KMeans(n_clusters=k, random_state=ct.seed(), n_init=10).fit(data).labels_))


@test_case(points=1, success_message="✅ Sur les montants bruts, un groupe énorme et deux petits groupes de très gros clients.")
def test_raw(kmeans_raw, dominant_variable):
    import numpy as np

    assert hasattr(kmeans_raw, "labels_"), "❌ kmeans_raw n'est pas entraîné : KMeans(...) puis .fit(spending)."
    assert sorted(np.bincount(kmeans_raw.labels_)) == _sizes(ct.load_wholesale()[ct.SPENDING]), (
        "❌ kmeans_raw doit être entraîné sur les dépenses brutes, spending."
    )
    answer = str(dominant_variable).strip().lower()
    assert answer in set(ct.SPENDING), "❌ Écrivez le nom exact d'une colonne entre guillemets."
    assert answer == "frais", "❌ Regardez spreads : quelle colonne a le plus grand écart-type ?"


@test_case(points=1, success_message="✅ Après préparation, trois groupes de tailles raisonnables : k-means regroupe enfin par type de panier.")
def test_prepared(kmeans):
    import numpy as np

    assert hasattr(kmeans, "labels_"), "❌ kmeans n'est pas entraîné : KMeans(...) puis .fit(X)."
    assert len(kmeans.labels_) == 440 and kmeans.n_clusters == 3, "❌ Gardez n_clusters=3 et entraînez sur X."
    assert sorted(np.bincount(kmeans.labels_)) == _sizes(ct._wholesale_scaled()), (
        "❌ kmeans doit être entraîné sur X (les données passées au log et normalisées), pas sur spending."
    )
