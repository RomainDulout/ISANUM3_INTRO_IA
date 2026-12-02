import hashlib

from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q4"
EXPECTED_HASH = "df7e70e5021544f4834bbee64a9e3789febc4be81470df629cad6ddb03320a5c"


@test_case(points=1, success_message="✅ L'inertie descend toujours ; la silhouette, elle, a un maximum.")
def test_curves(inertias, silhouettes, best_k_silhouette):
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    X = ct._wholesale_scaled()
    assert len(inertias) == 10, "❌ Il faut 10 inerties (k de 1 à 10) : un append à chaque tour de boucle."
    assert len(silhouettes) == 9, "❌ Il faut 9 silhouettes (k de 2 à 10)."
    expected_i = [KMeans(n_clusters=k, random_state=ct.seed(), n_init=10).fit(X).inertia_ for k in (1, 3, 10)]
    assert np.allclose([inertias[0], inertias[2], inertias[9]], expected_i, rtol=1e-4), "❌ inertias : model.inertia_."
    m3 = KMeans(n_clusters=3, random_state=ct.seed(), n_init=10).fit(X)
    assert abs(silhouettes[1] - silhouette_score(X, m3.labels_)) < 1e-4, "❌ silhouettes : silhouette_score(X, model.labels_)."
    assert best_k_silhouette is not ..., "❌ Remplacez les ... de best_k_silhouette."
    good = list(range(2, 11))[int(np.argmax(silhouettes))]
    assert int(best_k_silhouette) != int(np.argmax(silhouettes)), (
        "❌ np.argmax donne une position dans la liste, pas la valeur de k : list(k_values)[1:][np.argmax(silhouettes)]."
    )
    assert int(best_k_silhouette) == good, "❌ Lisez le graphique de droite : pour quel k la silhouette est-elle la plus haute ?"


@test_case(points=1, success_message="✅ Juste : plus il y a de groupes, plus chaque client est près de son centre. À la limite, un groupe par client, inertie nulle.")
def test_question(answer_inertia):
    answer = str(answer_inertia).strip().upper()
    assert answer in {"A", "B", "C", "D"}, "❌ Répondez par une lettre entre guillemets : \"A\", \"B\", \"C\" ou \"D\"."
    assert answer != "A", "❌ C'est l'inverse : une petite inertie veut dire des groupes serrés autour de leur centre."
    assert answer != "C", "❌ L'inertie mesure la cohésion : la distance de chaque client au centre de son propre groupe."
    assert answer != "D", "❌ Avec n_init=10, l'inertie bouge très peu d'une seed à l'autre. Regardez plutôt le sens de la courbe."
    assert hashlib.sha256(answer.encode()).hexdigest() == EXPECTED_HASH, "❌ Relisez les propositions."
