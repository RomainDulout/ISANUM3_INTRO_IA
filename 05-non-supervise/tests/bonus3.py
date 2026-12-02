from otter.test_files import test_case

OK_FORMAT = False
name = "bonus3"


@test_case(points=1, success_message="✅ Bonus 3 réussi : c'est de la compression d'image par clustering.")
def test_photo(image_16):
    import numpy as np
    from sklearn.datasets import load_sample_image

    photo = load_sample_image("china.jpg").astype(float)
    assert image_16 is not ..., "❌ Remplacez les ... de image_16."
    img = np.asarray(image_16, dtype=float)
    assert img.shape == photo.shape, f"❌ image_16 doit avoir la forme de la photo, {photo.shape} : .reshape(photo.shape)."
    n = len(np.unique(img.reshape(-1, 3), axis=0))
    assert n <= 16, f"❌ Votre image a {n} couleurs : 16 au maximum."
    gap = np.abs(img - photo).mean()
    assert gap < 9.5, f"❌ Écart moyen {gap:.1f} : il faut descendre sous 9,5. Les couleurs de votre palette sont-elles bien choisies ?"
