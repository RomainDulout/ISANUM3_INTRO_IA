from otter.test_files import test_case

import course_tools as ct

OK_FORMAT = False
name = "q1"


@test_case(points=1, success_message="✅ Environ 3 cycles sur 100 : c'est un événement rare.")
def test_rate(failure_rate):
    expected = ct.load_failures()["panne"].mean()
    assert failure_rate is not ..., "❌ Remplacez les ... de failure_rate."
    assert abs(float(failure_rate) - expected) < 1e-6, (
        "❌ failure_rate : la colonne panne vaut 0 ou 1, donc sa moyenne donne la part de pannes (un nombre entre 0 et 1)."
    )


@test_case(points=1, success_message="✅ Une excellente accuracy… pour un modèle qui ne détecte aucune panne.")
def test_baseline(baseline_accuracy, baseline_recall):
    X_train, X_val, X_test, y_train, y_val, y_test = ct._split_failures()
    expected = 1 - y_val.mean()
    assert baseline_accuracy is not ... and baseline_recall is not ..., "❌ Remplacez les ... des deux variables."
    assert abs(float(baseline_accuracy) - expected) < 1e-6, (
        "❌ baseline_accuracy : comparez la vérité de la validation aux prédictions du modèle de référence, la vérité en premier."
    )
    assert float(baseline_recall) == 0, "❌ baseline_recall : combien de pannes ce modèle détecte-t-il ?"
