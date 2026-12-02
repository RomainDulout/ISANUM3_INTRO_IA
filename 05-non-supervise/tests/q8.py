from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q8"


@test_case(points=1, success_message="✅ Laitier, épicerie, droguerie : l'axe 1 mesure le panier « revendeur ».")
def test_axis1(variables_axis1):
    import numpy as np
    from sklearn.decomposition import PCA

    weights = np.abs(PCA().fit(ct._wholesale_scaled()).components_[0])
    expected = {ct.SPENDING[i] for i in np.argsort(weights)[-3:]}
    answer = {str(v).strip().lower() for v in variables_axis1}
    assert "..." not in answer, "❌ Remplacez les \"...\" par des noms de colonnes."
    assert answer <= set(ct.SPENDING), "❌ Écrivez les noms exacts des colonnes, par exemple \"frais\"."
    assert len(answer) == 3, "❌ Il faut 3 colonnes différentes."
    assert answer == expected, "❌ Regardez la ligne « axe 1 » de la heatmap : les 3 plus grands poids en valeur absolue."
