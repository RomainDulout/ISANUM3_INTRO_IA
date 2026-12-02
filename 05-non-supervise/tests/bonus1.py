from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "bonus1"


@test_case(points=1, success_message="✅ Trouvé : regardez sa ligne, une de ses dépenses est minuscule. Erreur de saisie, ou client vraiment à part ?")
def test_atypical(most_atypical_customer):
    from sklearn.cluster import KMeans

    X = ct._wholesale_scaled()
    distances = KMeans(n_clusters=3, random_state=ct.seed(), n_init=10).fit(X).transform(X).min(axis=1)
    assert most_atypical_customer is not ..., "❌ Remplacez les ... de most_atypical_customer."
    assert int(most_atypical_customer) != int(distances.argmin()), "❌ C'est le client le plus proche de son centre : on cherche le plus éloigné."
    assert int(most_atypical_customer) == int(distances.argmax()), (
        "❌ kmeans.transform(X).min(axis=1) donne la distance de chaque client à son centre ; il faut la position de la plus grande (argmax)."
    )
