# Modélisation des locations de vélos à Washington

Ermilsonn Derys, projet de licence en groupe commencé en mars 2024

Pour un service de vélos en libre-service, deux journées à 5 000 locations peuvent correspondre à des usages bien différents. Les abonnés peuvent être nombreux en semaine et les visiteurs occasionnels prendre le relais le week-end. Pour préparer le service du lendemain, il faut aussi savoir de combien le nombre de trajets risque de s’écarter de la prévision. Avec les totaux de la ville, je peux étudier le volume journalier. Pour savoir à quelle station apporter des vélos, il me faudrait aussi les lieux de départ et de retour.

Dans le projet de licence, nous avions les nombres de locations à Washington pour chaque journée de 2011 et de 2012. Le fichier distingue les abonnés des utilisateurs occasionnels. Cette distinction change assez vite la lecture des résultats. Un jour travaillé, on compte en moyenne 3 978 locations d’abonnés contre 2 959 les autres jours. Pour les occasionnels, on passe dans le même temps de 1 371 à 607 locations. En ne gardant que le total, on masque une bonne partie de ces deux variations.

J’ai repris les 731 journées en Python avec deux objectifs. Le premier était de mesurer ce qui reste de cet écart une fois la météo et la saison prises en compte. Le second était de voir si le modèle permettait aussi d’anticiper le nombre de locations.

À calendrier et météo comparables, le nombre de locations varie encore. Le modèle de Poisson impose une relation précise entre la moyenne et l’ampleur de ces fluctuations. Lorsque les écarts autour de la moyenne sont plus grands que prévu par le modèle, on parle de surdispersion.

Dans quelle mesure la surdispersion modifie-t-elle l’analyse des deux publics et la qualité des estimations journalières ?

## De la comparaison des moyennes à la régression

Les colonnes casual et registered comptent des trajets. Une même personne peut donc apparaître plusieurs fois dans le total d’une journée. J’ai vérifié que leur somme redonne cnt et que chaque date n’apparaît qu’une fois. Pour décrire les usages, j’ajuste une régression par public. Pour la prévision du total, j’utilise directement cnt comme cible, sans introduire ses deux composantes parmi les variables.

Extrait de `velos.py`, lignes 76 à 78

```python
df = charger()
if df.dteday.duplicated().any() or not (df.casual + df.registered == df.cnt).all():
    raise ValueError("Vérifier la date et le total des locations")
```

Les deux vérifications portent sur des erreurs différentes. Une date répétée donnerait davantage de poids à cette journée. Un total différent de la somme des deux publics rendrait les trois séries difficiles à comparer.

Le nombre de locations Y du jour i est une variable de comptage. Je note sa moyenne conditionnelle μ. Dans les deux modèles comparés, je conserve la même relation entre cette moyenne et les variables explicatives.

$$
\log(\mu_i)=\beta_0+\beta_1 T_i+\beta_2 T_i^2+\beta_3 J_i+\boldsymbol{\gamma}^{\mathsf T}Z_i.
$$

T désigne la température normalisée du fichier et J l’indicatrice de jour travaillé. Les autres variables regroupent l’humidité, le vent, la catégorie de temps, le caractère férié, le mois et l’année. Le carré de la température permet à une même hausse de température d’avoir un effet différent en hiver et en période de forte chaleur.

Comme le caractère férié figure déjà dans l’équation, le coefficient de J compare, à calendrier et météo fixés, un jour travaillé à un jour non travaillé non férié. Il faut prendre l’exponentielle du coefficient avant de calculer le pourcentage de variation.

$$
100\,\frac{\mu(J=1)-\mu(J=0)}{\mu(J=0)}=100\,[\exp(\beta_3)-1].
$$

## Pourquoi reprendre le modèle de Poisson ?

La variance des locations varie beaucoup d’un jour à l’autre. Ce constat sur les données brutes ne suffit pas à rejeter Poisson. Même si la variance conditionnelle était égale à la moyenne, des journées dont les moyennes sont très différentes donneraient une série dispersée. J’ai donc calculé la dispersion résiduelle après ajustement. Avec n journées et p coefficients, le rapport de Pearson s’écrit

$$
\widehat{\phi}=\frac{1}{n-p}\sum_{i=1}^n\frac{(y_i-\widehat{\mu}_i)^2}{\widehat{\mu}_i}.
$$

Le numérateur de chaque terme mesure l’écart au carré entre les locations du jour et celles attendues. Je le divise par la variance que prévoit le modèle pour ce jour. Un rapport proche de 1 signifie que, globalement, la variabilité prévue est du même ordre que celle des observations. Une valeur de 127 ne signifie donc pas que le modèle prévoit 127 fois trop de locations.

Dans le quasi-Poisson, j’utilise ce rapport pour corriger la dispersion. Elle multiplie la variance de Poisson par une constante. Les erreurs standards des coefficients sont corrigées, mais les moyennes ajustées restent identiques. Je voulais vérifier si le fait de donner une importance différente aux journées les plus chargées changeait les résultats.

Dans la régression binomiale négative NB2, la variance conditionnelle vaut μ + αμ². Pour une moyenne de 5 000 et un α de 0,054, l’écart-type passe d’environ 71 sous Poisson à 1 164 sous NB2. Avec un terme quadratique, le rapport entre variance et moyenne augmente avec le niveau d’activité.

Extrait de `velos.py`, lignes 22 à 29

```python
def comparer(df, cible, formule):
    """Même équation de moyenne. NB2 estime une variance mu + alpha * mu²."""
    equation = formule.format(cible)
    poisson = smf.glm(equation, df, family=sm.families.Poisson()).fit(scale="X2")
    binomiale = smf.negativebinomial(equation, df).fit(method="bfgs", maxiter=500, disp=False)
    if not binomiale.mle_retvals["converged"]:
        raise RuntimeError(f"NB2 sans convergence pour {cible}")
    return poisson, binomiale
```

Le réglage X2 fournit directement le rapport de Pearson pour le quasi-Poisson. Pour NB2, je récupère la moyenne ajustée de chaque journée et le paramètre de dispersion du modèle correspondant. Je refais ensuite la somme pour chacune des trois séries.

Extrait de `velos.py`, lignes 81 à 85

```python
for cible in ("casual", "registered", "cnt"):
    poisson, nb = comparer(df, cible, FORMULE + " + C(yr)")
    mu = nb.predict(df)
    alpha = nb.params["alpha"]
    dispersion = (((df[cible] - mu) ** 2 / (mu + alpha * mu**2)).sum() / nb.df_resid)
```

Tableau 1. Dispersion résiduelle sur les deux années, à variables identiques.

| Série | Poisson avant correction | α estimé | NB2 |
| --- | --- | --- | --- |
| Occasionnels | 68,62 | 0,114 | 1,05 |
| Abonnés | 104,60 | 0,055 | 0,73 |
| Total | 126,98 | 0,054 | 0,76 |

Pour NB2, je reprends le même calcul de Pearson en remplaçant le dénominateur de chaque terme par la variance estimée. Le rapport est proche de 1 pour les occasionnels. Pour les abonnés, il descend à 0,73. La variance retenue est donc possiblement un peu forte pour une partie des journées. Je vérifie ensuite si les erreurs de prévision se suivent de jour en jour.

## Interprétation des écarts entre publics

Avec NB2, le rapport des moyennes ajustées atteint 1,315 pour les abonnés et 0,415 pour les occasionnels. Les variations brutes étaient respectivement de +34,4 % et de −55,8 %. Le calendrier et la météo modifient peu le sens de la comparaison. Je retrouve surtout une opposition entre les deux séries qui se compensait dans le total. Pour celui-ci, l’effet ajusté d’un jour travaillé est seulement de +4,3 %.

Extrait de `velos.py`, lignes 89 à 93

```python
effets[cible] = {
    "jour_ouvre": float(np.expm1(nb.params["workingday"])),
    "pluie_ou_neige": float(np.expm1(nb.params["C(weathersit)[T.3]"])),
    "croissance_2012": float(np.expm1(nb.params["C(yr)[T.1]"])),
}
```

La fonction expm1 calcule l’exponentielle du coefficient moins un. Pour les occasionnels, la valeur renvoyée est voisine de −0,585. Sur une journée de référence à 1 000 locations occasionnelles, le modèle en donnerait environ 415 en changeant seulement le statut de jour travaillé.

J’avais initialement interprété les trajets des abonnés comme des déplacements domicile-travail. La différence entre jours travaillés et non travaillés va dans ce sens, mais le fichier ne donne ni motif ni trajet individuel. J’en reste donc à une différence de fréquentation selon le calendrier.

## Estimation des journées de 2012

Pour prévoir février, je dispose de toutes les journées antérieures au 1er février. Je recommence le calcul au début de mars avec le mois supplémentaire. J’obtiens ainsi 335 estimations entre février et décembre. L’année et le mois de l’étude descriptive sont remplacés par une tendance exprimée en années. L’indicateur de jour travaillé est conservé. Pour toute date, la référence reprend la demande observée 28 jours plus tôt, donc le même jour de la semaine.

Extrait de `velos.py`, lignes 34 à 38

```python
formule = "{} ~ temp + I(temp**2) + hum + windspeed + C(weathersit) + workingday + tendance"
df = df.sort_values("dteday").copy()
df["tendance"] = df.instant / 365
df["quatre_semaines_avant"] = df.set_index("dteday").cnt.reindex(
    df.dteday - pd.Timedelta(days=28)).to_numpy()
```

Pour la référence à quatre semaines, je cherche la date exacte dans l’index. Le 1er mars 2012 est ainsi comparé au 2 février, deux jeudis. Un décalage de 28 lignes ne donnerait ce résultat que si toutes les dates intermédiaires étaient présentes.

Extrait de `velos.py`, lignes 39 à 45

```python
morceaux = []
for debut in pd.date_range("2012-02-01", "2012-12-01", freq="MS"):
    passe = df[df.dteday < debut]
    futur = df[(df.dteday >= debut) & (df.dteday < debut + pd.offsets.MonthBegin())]
    poisson, nb = comparer(passe, "cnt", formule)
    morceaux.append(futur.assign(poisson=poisson.predict(futur), nb2=nb.predict(futur)))
return pd.concat(morceaux)
```

La référence est disponible la veille de chaque journée. Elle ne serait pas toujours disponible dès le premier jour du mois, contrairement aux coefficients déjà calculés. Cette distinction compte pour fixer l’horizon de comparaison. Pour les deux régressions, j’utilise d’abord la météo réellement observée le jour considéré.

J’ai vérifié le découpage en remplaçant par zéro tous les totaux de décembre 2012, puis en relançant la prévision.

Extrait de `test_velos.py`, lignes 13 à 19

```python
def test_aucune_cible_du_mois_dans_le_modele():
    df = charger()
    premier = prevoir_2012(df)
    df.loc[df.dteday >= "2012-12-01", "cnt"] = 0
    second = prevoir_2012(df)
    assert len(premier) == 335
    np.testing.assert_allclose(premier[["poisson", "nb2"]], second[["poisson", "nb2"]])
```

Les deux colonnes de prévisions restent identiques. Les totaux de décembre servent au calcul de l’erreur, sans entrer dans l’estimation des coefficients du mois. Ce contrôle laisse les données météo inchangées.

Je calcule la moyenne des écarts en valeur absolue, ou MAE. Prévoir 4 500 trajets quand il y en a 5 000 donne la même erreur absolue que d’en prévoir 5 500. La RMSE élève d’abord les écarts au carré, en fait la moyenne puis en prend la racine carrée. Cette mesure donne plus de poids aux journées où je me trompe beaucoup.

Tableau 2. Erreurs en locations par jour pour les 335 journées communes.

| Méthode | MAE | RMSE | MAE hors 29 octobre |
| --- | --- | --- | --- |
| Quasi-Poisson | 666,62 | 895,02 | 660,66 |
| Binomiale négative | 734,94 | 979,83 | 729,03 |
| Même jour quatre semaines avant | 1 243,41 | 1 711,37 | 1 226,91 |

L’erreur absolue moyenne du quasi-Poisson est inférieure de 68,32 locations. En retirant le passage de l’ouragan Sandy, le 29 octobre, je retrouve pratiquement le même écart. La décomposition mensuelle m’a donné une explication plus précise.

![Erreur absolue moyenne par mois en 2012, avec la météo observée.](resultats/analyse_rapport.png)

La binomiale négative fait mieux en février, mars, octobre et novembre. En juillet, son erreur atteint 936,46 locations contre 587,38. À lui seul, ce mois représente 31 × 349,08 locations sur les 335 × 68,32 d’écart cumulé, soit environ 47 %. Le choix de la variance ne garantit donc pas un gain uniforme sur les prévisions.

## Que reste-t-il si on retire la météo ?

En pratique, au moment de prévoir le lendemain, je ne connais pas les conditions exactes de la journée. Je n’avais pas les prévisions archivées de Washington. J’ai refait les onze ajustements en retirant toutes les mesures météorologiques, puis en ajoutant un effet propre à chaque mois pour vérifier si la saison pouvait compenser une partie de l’information manquante.

Extrait de `velos.py`, lignes 57 à 61

```python
for mois, test in previsions.groupby("mnth"):
    passe = jours[jours.dteday < test.dteday.min()]
    p, nb = comparer(passe, "cnt", "{} ~ workingday + tendance")
    formule = "{} ~ workingday + tendance + C(mnth)"
    saison, nb_saison = comparer(passe, "cnt", formule)
```

Je garde le même découpage mensuel pour les quatre essais. Dans la dernière formule, C(mnth) crée des indicatrices. Une variable numérique allant de 1 à 12 imposerait le même effet sur le logarithme de la moyenne de janvier à février et de juillet à août.

Extrait de `velos.py`, lignes 48 à 49

```python
def mae(previsions, colonne):
    return float((previsions.cnt - previsions[colonne]).abs().mean())
```

Tableau 3. MAE journalière, pondérée par le nombre de jours de chaque mois.

| Variables | Quasi-Poisson | NB2 |
| --- | --- | --- |
| Tendance, jour travaillé, météo observée | 667 | 735 |
| Tendance et jour travaillé | 1 428 | 1 441 |
| Tendance, jour travaillé et mois | 1 455 | 1 653 |

Le modèle le plus simple sans météo se trompe de 3 543 locations par jour en décembre. L’ajout du mois ramène cette erreur à 1 524 mais provoque une erreur de 3 236 en mai. Au début de l’exercice, chaque mois à venir n’a encore été observé qu’une fois l’année précédente. Son coefficient risque d’absorber les conditions particulières de 2011.

## La croissance observée se poursuit-elle pendant tout le mois ?

En soustrayant les locations observées des estimations du quasi-Poisson, je trouve un excédent moyen de 165 trajets par jour. De février à avril, les trois moyennes mensuelles sont négatives. De mai à décembre, les huit sont positives. La sous-estimation du printemps masque donc une partie de la surestimation qui suit.

Le nombre de locations augmente fortement entre 2011 et 2012. Le modèle prolonge chaque jour cette croissance à partir de la tendance passée. Pour mesurer la part liée à cette prolongation, je garde les mêmes coefficients et les mêmes observations météo. Seule la variable de temps reste bloquée à sa dernière valeur connue au début du mois.

Extrait de `diagnostic.py`, lignes 11 à 19

```python
for mois, test in previsions.groupby("mnth"):
    passe = jours[jours.dteday < test.dteday.min()]
    formule = "{} ~ temp + I(temp**2) + hum + windspeed + C(weathersit) + workingday"
    modele, _ = comparer(passe, "cnt", formule + " + tendance")
    # Même modèle, mais le temps s'arrête à la dernière date connue.
    fige = test.assign(tendance=passe.tendance.max())
    erreurs = test[["poisson", "nb2", "quatre_semaines_avant"]].sub(test.cnt, axis=0)
    erreurs["tendance_figee"] = modele.predict(fige) - test.cnt
    morceaux.append(erreurs.assign(mois=mois))
```

Tableau 4. Effet de la prolongation de la tendance, en locations par jour.

| Période | Biais initial | Biais temps figé | MAE initiale | MAE temps figé |
| --- | --- | --- | --- | --- |
| Mars | −548 | −644 | 759 | 822 |
| Juin | +522 | +372 | 721 | 634 |
| Décembre | +670 | +592 | 1 057 | 1 009 |
| Ensemble | +165 | +48 | 667 | 650 |

Le prolongement de la tendance ajoute en moyenne 117 trajets par jour. L’interrompre aggrave l’erreur en mars et la réduit en juin. En décembre, il reste encore 592 trajets de trop par jour. L’extrapolation explique une partie de l’excès, mais le dernier mois demande une autre explication.

J’ai rapproché chaque erreur signée de celle de la veille. Leur corrélation vaut 0,45 avec la tendance initiale et 0,43 avec le temps figé. Les erreurs tendent à se suivre. Des périodes de plusieurs jours consécutifs sont donc plus informatives pour juger la tenue du modèle que des journées tirées au hasard. Cet essai a été imaginé après examen de 2012 et demanderait une autre année pour être confirmé.

## Conclusion

Je retiens la binomiale négative pour décrire les écarts entre abonnés et occasionnels. Elle donne une représentation de la dispersion plus proche de celle observée, particulièrement pour les occasionnels. Pour la demande totale, le quasi-Poisson estime mieux les 335 journées si je lui fournis la météo du jour.

Sans météo observée, aucune des quatre variantes testées ne fait mieux que les 1 243 locations d’erreur de la référence à quatre semaines. Avant de proposer un modèle pour organiser la mise à disposition des vélos, je referais l’essai avec de véritables bulletins de la veille.

## Sources et calculs

Les commandes se lancent depuis le dossier du projet après installation des dépendances du README.

```bash
python velos.py
python diagnostic.py
```

- [Fanaee-T et Gama, Bike Sharing Dataset, UCI](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)

Le script `diagnostic.py` écrit les résultats complémentaires dans [diagnostic.csv](resultats/diagnostic.csv).
