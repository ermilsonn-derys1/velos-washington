"""Vélos en libre-service à Washington : qui roule, quand, et peut-on prévoir la demande ?"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

RESULTATS = Path("resultats")
BLEU, ORANGE = "#257de0", "#f47230"
FORMULE = "{} ~ temp + I(temp**2) + hum + windspeed + C(weathersit) + workingday + holiday + C(mnth)"


def charger(chemin="donnees/day.csv"):
    df = pd.read_csv(chemin, parse_dates=["dteday"])
    df["annee"] = df.dteday.dt.year
    return df


def comparer(df, cible, formule):
    """Même équation de moyenne. NB2 estime une variance mu + alpha * mu²."""
    equation = formule.format(cible)
    poisson = smf.glm(equation, df, family=sm.families.Poisson()).fit(scale="X2")
    binomiale = smf.negativebinomial(equation, df).fit(method="bfgs", maxiter=500, disp=False)
    if not binomiale.mle_retvals["converged"]:
        raise RuntimeError(f"NB2 sans convergence pour {cible}")
    return poisson, binomiale


def prevoir_2012(df):
    """Réestimation mensuelle et estimation conditionnelle à la météo du jour."""
    formule = "{} ~ temp + I(temp**2) + hum + windspeed + C(weathersit) + workingday + tendance"
    df = df.sort_values("dteday").copy()
    df["tendance"] = df.instant / 365
    df["quatre_semaines_avant"] = df.set_index("dteday").cnt.reindex(
        df.dteday - pd.Timedelta(days=28)).to_numpy()
    morceaux = []
    for debut in pd.date_range("2012-02-01", "2012-12-01", freq="MS"):
        passe = df[df.dteday < debut]
        futur = df[(df.dteday >= debut) & (df.dteday < debut + pd.offsets.MonthBegin())]
        poisson, nb = comparer(passe, "cnt", formule)
        morceaux.append(futur.assign(poisson=poisson.predict(futur), nb2=nb.predict(futur)))
    return pd.concat(morceaux)


def mae(previsions, colonne):
    return float((previsions.cnt - previsions[colonne]).abs().mean())


def bilan_mensuel(df, previsions):
    """Que reste-t-il du modèle de comptage sans météo observée ?"""
    jours = df.copy()
    jours["tendance"] = jours.instant / 365
    lignes = []
    for mois, test in previsions.groupby("mnth"):
        passe = jours[jours.dteday < test.dteday.min()]
        p, nb = comparer(passe, "cnt", "{} ~ workingday + tendance")
        formule = "{} ~ workingday + tendance + C(mnth)"
        saison, nb_saison = comparer(passe, "cnt", formule)
        lignes.append({
            "mois": mois, "jours": len(test),
            "poisson": mae(test, "poisson"), "nb2": mae(test, "nb2"),
            "poisson_sans_meteo": (p.predict(test) - test.cnt).abs().mean(),
            "nb2_sans_meteo": (nb.predict(test) - test.cnt).abs().mean(),
            "poisson_mois": (saison.predict(test) - test.cnt).abs().mean(),
            "nb2_mois": (nb_saison.predict(test) - test.cnt).abs().mean(),
            "j28": mae(test, "quatre_semaines_avant"),
        })
    pd.DataFrame(lignes).to_csv(RESULTATS / "par_mois.csv", index=False, float_format="%.2f")


def main():
    RESULTATS.mkdir(exist_ok=True)
    df = charger()
    if df.dteday.duplicated().any() or not (df.casual + df.registered == df.cnt).all():
        raise ValueError("Vérifier la date et le total des locations")

    effets, diagnostics = {}, []
    for cible in ("casual", "registered", "cnt"):
        poisson, nb = comparer(df, cible, FORMULE + " + C(yr)")
        mu = nb.predict(df)
        alpha = nb.params["alpha"]
        dispersion = (((df[cible] - mu) ** 2 / (mu + alpha * mu**2)).sum() / nb.df_resid)
        diagnostics.append({"serie": cible, "pearson_poisson": poisson.scale, "alpha": alpha,
                            "pearson_nb2": dispersion, "aic_poisson": -2 * poisson.model.loglike(poisson.params, scale=1) + 2 * len(poisson.params),
                            "aic_nb2": nb.aic})
        effets[cible] = {
            "jour_ouvre": float(np.expm1(nb.params["workingday"])),
            "pluie_ou_neige": float(np.expm1(nb.params["C(weathersit)[T.3]"])),
            "croissance_2012": float(np.expm1(nb.params["C(yr)[T.1]"])),
        }
    pd.DataFrame(diagnostics).to_csv(RESULTATS / "dispersion.csv", index=False, float_format="%.5f")
    previsions = prevoir_2012(df)
    bilan_mensuel(df, previsions)
    normal = previsions[previsions.dteday != "2012-10-29"]
    erreurs = []
    for nom in ("poisson", "nb2", "quatre_semaines_avant"):
        erreurs.append({"modele": nom, "jours": len(previsions), "mae": mae(previsions, nom),
                        "mae_hors_sandy": mae(normal, nom),
                        "rmse": ((previsions.cnt - previsions[nom])**2).mean()**0.5})
    pd.DataFrame(erreurs).to_csv(RESULTATS / "comparaison.csv", index=False, float_format="%.2f")
    resume = {
        "totaux": df.groupby("annee")[["casual", "registered", "cnt"]].sum().to_dict("index"),
        "effets_nb2": effets,
        "mae_nb2": mae(previsions, "nb2"),
        "mae_poisson": mae(previsions, "poisson"),
        "mae_quatre_semaines_avant": mae(previsions, "quatre_semaines_avant"),
        "mae_nb2_hors_sandy": mae(normal, "nb2"),
        "demande_moyenne": float(previsions.cnt.mean()),
    }
    (RESULTATS / "resume.json").write_text(json.dumps(resume, indent=2))
    print(json.dumps(resume, indent=2))

    jours = ["Dim", "Lun", "Mar", "Mer", "Jeu", "Ven", "Sam"]
    moyenne = df.groupby("weekday")[["casual", "registered"]].mean().iloc[[1, 2, 3, 4, 5, 6, 0]]
    moyenne.to_csv(RESULTATS / "semaine.csv", float_format="%.1f")
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    for colonne, couleur, nom in (("registered", BLEU, "Abonnés"), ("casual", ORANGE, "Occasionnels")):
        ax.plot([jours[j] for j in moyenne.index], moyenne[colonne], color=couleur, lw=2, marker="o", ms=8)
        ax.annotate(nom, (6, moyenne[colonne].iloc[-1]), xytext=(10, 0), textcoords="offset points", va="center")
    ax.set(title="Les abonnés roulent en semaine, les occasionnels le week-end", ylabel="Locations par jour", ylim=0)
    ax.set_xlim(-0.2, 7.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e8e8e8", lw=0.8)
    fig.savefig(RESULTATS / "semaine.png", dpi=160)


if __name__ == "__main__":
    main()
