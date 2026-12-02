from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "bonus2"


@test_case(points=1, success_message="✅ Avec assez de départs, votre k-means retrouve l'inertie de scikit-learn : c'est exactement ce que fait n_init.")
def test_restarts(inertias_20, best_my_inertia):
    import numpy as np
    from sklearn.cluster import KMeans

    assert inertias_20 is not ... and best_my_inertia is not ..., "❌ Remplacez les ... par vos calculs."
    values = np.asarray(inertias_20, dtype=float)
    assert values.shape == (20,), "❌ inertias_20 doit contenir 20 inerties, une par seed de 0 à 19."
    assert np.isclose(float(best_my_inertia), values.min()), "❌ best_my_inertia : la plus petite des 20 inerties."
    reference = KMeans(n_clusters=3, random_state=ct.seed(), n_init=10).fit(ct._wholesale_scaled()).inertia_
    assert values.min() > reference * 0.99, "❌ Ces inerties sont trop petites pour k = 3 : avez-vous bien utilisé X et k = 3 ?"
    assert values.min() < reference * 1.005, (
        "❌ Votre meilleure inertie reste au-dessus de celle de scikit-learn : vérifiez que chaque seed donne un départ différent."
    )
