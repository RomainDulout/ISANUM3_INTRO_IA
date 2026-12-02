from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q6"


@test_case(points=1, success_message="✅ Un accord nettement au-dessus du hasard : k-means a retrouvé en grande partie le canal, sans jamais le voir.")
def test_channel(kmeans2, agreement):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score

    assert hasattr(kmeans2, "labels_"), "❌ kmeans2 n'est pas entraîné : KMeans(...) puis .fit(X)."
    assert kmeans2.n_clusters == 2, "❌ kmeans2 doit avoir 2 groupes."
    channel = ct.load_wholesale()["canal"]
    expected = adjusted_rand_score(channel, KMeans(n_clusters=2, random_state=ct.seed(), n_init=10).fit(ct._wholesale_scaled()).labels_)
    assert agreement is not ..., "❌ Remplacez les ... de agreement."
    assert abs(adjusted_rand_score(channel, kmeans2.labels_) - expected) < 1e-6, "❌ kmeans2 doit être entraîné sur X."
    assert abs(float(agreement) - expected) < 1e-6, "❌ agreement : adjusted_rand_score(df[\"canal\"], kmeans2.labels_)."
