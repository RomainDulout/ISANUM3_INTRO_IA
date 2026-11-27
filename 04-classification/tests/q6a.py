from otter.test_files import test_case

OK_FORMAT = False
name = "q6a"


@test_case(points=1, success_message="✅ Vous avez bien repéré les quatre cases.")
def test_cases(TP, FN, FP, TN):
    assert ... not in (TP, FN, FP, TN), "❌ Remplacez les ... de TP, FN, FP et TN par des nombres lus dans le tableau."
    if (TP, FN, FP, TN) == (30, 20, 10, 940):
        raise AssertionError("❌ Vous avez inversé FN et FP. FN = panne ratée : vraiment en panne, mais prédit OK (ligne du bas, colonne de gauche).")
    assert TN == 940, "❌ TN (vrai négatif) : vraiment OK et prédit OK, la case en haut à gauche."
    assert TP == 30, "❌ TP (vrai positif) : vraiment en panne et prédit panne, la case en bas à droite."
    assert FN == 10, "❌ FN (panne ratée) : vraiment en panne mais prédit OK, la case en bas à gauche."
    assert FP == 20, "❌ FP (fausse alerte) : vraiment OK mais prédit panne, la case en haut à droite."


@test_case(points=1, success_message="✅ Accuracy 97 %, mais recall 75 % et precision 60 % : ce sont les deux derniers qu'il faut regarder.")
def test_metrics(manual_accuracy, recall_manual, precision_manual, f1_manual):
    values = (manual_accuracy, recall_manual, precision_manual, f1_manual)
    assert ... not in values, "❌ Remplacez les ... des quatre métriques."
    assert abs(float(manual_accuracy) - 0.97) < 1e-3, (
        "❌ manual_accuracy : (TP + TN) / total. Le total, c'est les 4 cases additionnées (1 000)."
    )
    if abs(float(recall_manual) - 0.6) < 1e-3:
        raise AssertionError("❌ recall_manual : vous avez calculé la precision. Le recall regarde les vraies pannes : TP / (TP + FN).")
    assert abs(float(recall_manual) - 0.75) < 1e-3, (
        "❌ recall_manual = TP / (TP + FN) : parmi les 40 vraies pannes (ligne du bas), combien sont détectées ?"
    )
    assert abs(float(precision_manual) - 0.6) < 1e-3, (
        "❌ precision_manual = TP / (TP + FP) : parmi les 50 alertes (colonne de droite), combien sont de vraies pannes ?"
    )
    assert abs(float(f1_manual) - 2 * 0.6 * 0.75 / 1.35) < 1e-3, (
        "❌ f1_manual : reprenez la formule du F1-score donnée plus haut, avec precision_manual et recall_manual. Attention aux parenthèses autour de la somme."
    )
