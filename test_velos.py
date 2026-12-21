import numpy as np
from velos import FORMULE, charger, comparer, prevoir_2012


def test_surdispersion_et_nb2():
    df = charger()
    poisson, nb = comparer(df, "cnt", FORMULE + " + C(yr)")
    assert poisson.scale > 1
    assert nb.params["alpha"] > 0
    assert np.isfinite(nb.predict(df)).all()


def test_aucune_cible_du_mois_dans_le_modele():
    df = charger()
    premier = prevoir_2012(df)
    df.loc[df.dteday >= "2012-12-01", "cnt"] = 0
    second = prevoir_2012(df)
    assert len(premier) == 335
    np.testing.assert_allclose(premier[["poisson", "nb2"]], second[["poisson", "nb2"]])
