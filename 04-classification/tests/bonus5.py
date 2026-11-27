from otter.test_files import test_case

OK_FORMAT = False
name = "bonus5"


@test_case(points=1, success_message="✅ Un bon recall sur les tumeurs malignes : ici, rater un cancer est l'erreur la plus grave.")
def test_cancer(recall_cancer):
    assert recall_cancer is not ..., "❌ Remplacez les ... de recall_cancer."
    assert 0 <= float(recall_cancer) <= 1, "❌ Un recall est entre 0 et 1."
    assert float(recall_cancer) >= 0.8, (
        "❌ Votre recall sur les tumeurs malignes est faible. Avez-vous indiqué à recall_score que la classe positive est la classe 0 (maligne) ? Pensez aussi à normaliser si vous utilisez un k-NN."
    )
