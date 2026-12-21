# Vélos à Washington : deux publics, deux semaines

À Washington, les jours travaillés sont associés à 31 % de locations supplémentaires chez les abonnés et à 59 % de moins chez les occasionnels. Les données décrivent les trajets sans en donner le motif.

[Rapport en Markdown](RAPPORT.md) et [version PDF](RAPPORT.pdf).

Pour préparer la journée du lendemain, un service de vélos partagés doit estimer le nombre de trajets. La MAE indique de combien de locations on se trompe en moyenne, quel que soit le sens de l’erreur. La RMSE donne davantage de poids aux grosses erreurs.

## Erreurs en locations par jour

| Méthode | MAE | RMSE | MAE hors 29 octobre |
| --- | --- | --- | --- |
| Quasi-Poisson | 666,62 | 895,02 | 660,66 |
| Binomiale négative | 734,94 | 979,83 | 729,03 |
| Même jour quatre semaines avant | 1 243,41 | 1 711,37 | 1 226,91 |

## Des jours très différents

Même une fois la météo et le calendrier pris en compte, le rapport de Pearson atteint 127 pour le total journalier sous Poisson. Le quasi-Poisson ajuste les erreurs standards. La binomiale négative laisse la variance croître plus vite lorsque la demande augmente.

## Le test sur 335 jours

De février à décembre 2012, je réestime les modèles chaque mois. L’erreur moyenne vaut 667 locations pour le quasi-Poisson, 735 pour la binomiale négative et 1 243 pour la référence à quatre semaines.

## Sans la météo du jour

En retirant les variables météo, l’erreur du quasi-Poisson monte à 1 428 locations. Ajouter le mois la porte à 1 455. La référence à quatre semaines fait mieux dans les deux cas. Il reste à tester des prévisions météo archivées.

## Ce que je retiens

Pour décrire la dispersion, la binomiale négative est plus convaincante. Sur ces dates, le quasi-Poisson estime mieux la moyenne. Cette comparaison concerne les modèles qui utilisent la météo observée.

## La prévision est-elle trop haute ?

Le quasi-Poisson surestime la demande de 165 locations par jour en moyenne. En gardant la tendance au niveau du dernier jour connu, cet excès tombe à 48. En mars, la prévision était déjà trop basse et la modification aggrave l’erreur. Cet essai utilise toujours la météo observée.

Après préparation des données, `python diagnostic.py` reproduit ce contrôle et enregistre le [détail des résultats](resultats/diagnostic.csv).

## Lancer le projet

Utiliser Python 3.13 dans le dossier du projet.

```
pip install -r requirements.txt
python velos.py
python -m pytest
```

Données : Fanaee-T et Gama, [Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), UCI (CC BY 4.0).

Projet de licence mené en groupe en mars 2024, refait en Python pour m'entraîner.
