import hashlib

from otter.test_files import test_case

OK_FORMAT = False
name = "q4"


@test_case(points=1, success_message="✅ Degré 1 : trop rigide. Degré 12 : par cœur. Le bon modèle est entre les deux.")
def test_diagnostic(answer_degree_1, answer_degree_12):
    r1 = str(answer_degree_1).strip().upper()
    r12 = str(answer_degree_12).strip().upper()
    assert r1 in {"A", "B", "C"} and r12 in {"A", "B", "C"}, "❌ Répondez par une lettre entre guillemets : \"A\", \"B\" ou \"C\"."
    assert hashlib.sha256(r1.encode()).hexdigest() == "559aead08264d5795d3909718cdd05abd49572e84fe55590eef31a88a08fdffd", (
        "❌ Degré 1 : la droite fait-elle beaucoup d'erreurs, même sur les 30 points d'entraînement ?"
    )
    assert hashlib.sha256(r12.encode()).hexdigest() == "6b23c0d5f35d1b11f9b683f0b0a617355deb11277d91ae091d399c655b87940d", (
        "❌ Degré 12 : comparez son erreur d'entraînement et son erreur de test."
    )
