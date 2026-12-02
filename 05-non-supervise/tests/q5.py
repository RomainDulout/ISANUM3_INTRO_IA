import hashlib

from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q5"
EXPECTED_HASH = "6b23c0d5f35d1b11f9b683f0b0a617355deb11277d91ae091d399c655b87940d"


@test_case(points=1, success_message="✅ Le profil médian de chaque groupe : c'est lui qu'on montre au commercial.")
def test_profile(profile, cluster_droguerie):
    import numpy as np
    from sklearn.cluster import KMeans

    labels = KMeans(n_clusters=3, random_state=ct.seed(), n_init=10).fit(ct._wholesale_scaled()).labels_
    expected = ct.load_wholesale()[ct.SPENDING].groupby(labels).median()
    assert hasattr(profile, "columns"), "❌ Remplacez les ... de profile : df.groupby(\"groupe\")[variables].median()."
    assert all(v in profile.columns for v in ct.SPENDING), "❌ profile : df.groupby(\"groupe\")[variables].median()."
    means = profile[ct.SPENDING].to_numpy(dtype=float)
    assert np.allclose(means, expected.to_numpy(dtype=float)), (
        "❌ profile doit contenir les médianes (median), pas les moyennes, des groupes de kmeans."
    )
    assert cluster_droguerie is not ..., "❌ Remplacez les ... de cluster_droguerie."
    assert int(cluster_droguerie) == int(expected["droguerie"].idxmax()), "❌ cluster_droguerie : profile[\"droguerie\"].idxmax()."


@test_case(points=1, success_message="✅ Des commerces de détail : ils achètent pour revendre, pas pour cuisiner.")
def test_question(answer_profile):
    answer = str(answer_profile).strip().upper()
    assert answer in {"A", "B", "C", "D"}, "❌ Répondez par une lettre entre guillemets."
    assert answer != "A", "❌ Ce groupe achète très peu de produits frais : ce n'est pas le panier de quelqu'un qui cuisine."
    assert answer != "B", "❌ Un café dépenserait peu en droguerie : ce groupe revend plutôt ce qu'il achète."
    assert answer != "D", "❌ Les groupes ont des paniers très différents : ce n'est pas le hasard."
    assert hashlib.sha256(answer.encode()).hexdigest() == EXPECTED_HASH, "❌ Relisez les propositions."
