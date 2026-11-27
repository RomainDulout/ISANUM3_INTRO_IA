from otter.test_files import test_case

OK_FORMAT = False
name = "q4"


@test_case(points=1, success_message="✅ Le couple : c'est l'effort que subit la machine. Votre groupe l'avait-il trouvé ?")
def test_root(root_variable):
    answer = str(root_variable).strip().lower()
    assert answer not in {"", "..."}, "❌ Écrivez le nom de la variable entre guillemets."
    assert answer == "couple", "❌ Regardez la case tout en haut de l'arbre : sa première ligne est de la forme « variable <= seuil »."
