from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q2"


def _toy():
    import numpy as np

    rng = np.random.default_rng(0)
    centres = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    data = np.vstack([c + rng.normal(0, 0.5, size=(20, 2)) for c in centres])
    truth = np.repeat([0, 1, 2], 20)
    return data, truth


@test_case(points=1, success_message="✅ Votre fonction retrouve trois groupes bien nets sur des points de test.")
def test_function(my_kmeans):
    import numpy as np
    from sklearn.metrics import adjusted_rand_score

    data, truth = _toy()
    scores = []
    for seed in range(10):
        result = my_kmeans(data, 3, seed=seed)
        assert result is not ... and isinstance(result, tuple) and len(result) == 2, (
            "❌ my_kmeans doit renvoyer deux tableaux : return labels, centers."
        )
        labels, centers = np.asarray(result[0]), np.asarray(result[1], dtype=float)
        assert labels.shape == (60,), "❌ labels doit contenir un numéro de groupe par ligne de data."
        assert centers.shape == (3, 2), "❌ centers doit contenir k lignes (une par centre), avec autant de colonnes que data."
        assert set(np.unique(labels)) <= {0, 1, 2}, "❌ Les numéros de groupe vont de 0 à k − 1."
        scores.append(adjusted_rand_score(truth, labels))
    assert max(scores) > 0.99, (
        "❌ Sur trois paquets de points bien séparés, votre fonction ne retrouve jamais les trois paquets. "
        "Vérifiez l'affectation (np.argmin des distances, axis=1) et le déplacement (moyenne de chaque groupe)."
    )


@test_case(points=1, success_message="✅ Votre k-means s'est arrêté sur un découpage stable, et votre inertie est juste.")
def test_result(my_labels, my_centers, my_inertia):
    import numpy as np

    X = ct._wholesale_scaled()
    labels, centers = np.asarray(my_labels), np.asarray(my_centers, dtype=float)
    assert labels.shape == (440,) and centers.shape == (3, 6), "❌ my_kmeans(X, 3, ...) doit donner 440 numéros et 3 centres de 6 colonnes."
    means = np.array([X[labels == j].mean(axis=0) for j in range(3)])
    assert np.allclose(centers, means, atol=1e-6), (
        "❌ Chaque centre doit être la moyenne des clients de son groupe : l'étape « déplacer » ou l'arrêt est à revoir."
    )
    nearest = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    assert np.array_equal(nearest, labels), (
        "❌ Certains clients ne sont pas dans le groupe du centre le plus proche : l'algorithme ne s'est pas arrêté au bon moment."
    )
    assert my_inertia is not ..., "❌ Remplacez les ... de my_inertia."
    expected = ((X - centers[labels]) ** 2).sum()
    assert not np.isclose(float(my_inertia), np.sqrt(((X - centers[labels]) ** 2).sum(axis=1)).sum()), (
        "❌ L'inertie additionne les distances AU CARRÉ, pas les distances."
    )
    assert np.isclose(float(my_inertia), expected, rtol=1e-6), (
        "❌ my_inertia : la somme, sur tous les clients, du carré de la distance au centre de son groupe (my_centers[my_labels])."
    )
