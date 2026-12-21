"""Examiner le rôle de la tendance à météo identique."""
import pandas as pd
from velos import RESULTATS, charger, comparer, prevoir_2012


def main():
    jours = charger()
    jours["tendance"] = jours.instant / 365
    previsions = prevoir_2012(jours)
    morceaux = []
    for mois, test in previsions.groupby("mnth"):
        passe = jours[jours.dteday < test.dteday.min()]
        formule = "{} ~ temp + I(temp**2) + hum + windspeed + C(weathersit) + workingday"
        modele, _ = comparer(passe, "cnt", formule + " + tendance")
        # Même modèle, mais le temps s'arrête à la dernière date connue.
        fige = test.assign(tendance=passe.tendance.max())
        erreurs = test[["poisson", "nb2", "quatre_semaines_avant"]].sub(test.cnt, axis=0)
        erreurs["tendance_figee"] = modele.predict(fige) - test.cnt
        morceaux.append(erreurs.assign(mois=mois))
    table = pd.concat(morceaux)
    lignes = []
    for mois, bloc in [("ensemble", table), *table.groupby("mois")]:
        for nom, e in bloc.drop(columns="mois").items():
            lignes.append({"mois": mois, "modele": nom, "jours": len(e),
                           "biais": e.mean(), "MAE": e.abs().mean(), "somme": e.sum(),
                           "correlation_veille": e.autocorr()})
    return pd.DataFrame(lignes)


if __name__ == "__main__":
    RESULTATS.mkdir(exist_ok=True)
    main().to_csv(RESULTATS / "diagnostic.csv", index=False, float_format="%.4f")
