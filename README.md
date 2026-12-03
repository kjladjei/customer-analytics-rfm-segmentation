# Analyse client RFM


Cette étude décrit les clients d'une boutique en ligne à partir de leur 
historique de transactions. Elle suit les étapes de nettoyage, d'exploration,
de calcul des indicateurs RFM (récence, fréquence, montant), puis de
segmentation par K-means.

## Structure du dépôt

```text
customer-analytics-rfm-segmentation/
├── analyse_client_rfm.py
├── README.md
├── requirements.txt
├── .gitignore
├── assets/                 # Illustrations explicatives
├── data/                   # Données sources et tables intermédiaires
└── figures/                # Graphiques PNG générés par le script
```

Le script `analyse_client_rfm.py` exécute l'analyse de bout en bout et
enregistre les graphiques dans `figures/`, séparément des illustrations fixes
du dossier `assets/`.

## Installation et exécution

Utilisez Python 3.12 ou une version stable compatible avec pandas,
matplotlib et scikit-learn. Python 3.16.0a2 est une version alpha et n'est pas
recommandée pour ces dépendances.

```py -3.12 -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.txt```


Le script lit `data/transaction_dataset.csv`, recrée les tables
`customer_dataset.csv` et `user_dataset.csv`, puis exporte la segmentation dans
`data/rfm_segments.csv`. Il génère également les graphiques PNG dans `figures/`
et se termine sans ouvrir de fenêtre ni attendre d'action de l'utilisateur.

Dans VS Code, sélectionnez l'environnement `.venv` comme interpréteur Python.

## Quelques résultats

L'évolution mensuelle montre une hausse du chiffre d'affaires entre septembre
et novembre. Décembre ne couvre que neuf jours ; sa valeur ne se compare donc
pas directement aux mois complets.

![Évolution mensuelle du chiffre d'affaires](figures/ca_mensuel.png)

*Une hausse de l’activité est observée en fin d’année. Toutefois, les montants doivent être interprétés avec prudence en raison du traitement des annulations présenté dans la section « Méthode et limites*

L'inertie relative diminue avec le nombre de classes, sans faire apparaître de
coude net. Le choix de quatre classes reste un compromis exploratoire plutôt
qu'un seuil démontré par le graphique.

![Inertie relative selon le nombre de classes](figures/inertie_kmeans.png)

La figure RFM met en évidence des segments distincts, mais aussi le rôle
important de la récence et le déséquilibre des montants et des fréquences.

![Visualisation des segments selon les indicateurs RFM](figures/segments_rfm.png)

*Les axes de fréquence et de montant sont logarithmiques pour rendre visibles
les clients moins dépensiers et moins fréquents.*


## Principaux résultats

1. **Nettoyage des transactions** : environ 25 % des lignes sans `CustomerID` ont été écartées (l'analyse porte uniquement sur les clients identifiés). Les doublons ont été conservés car, sans colonne produit, deux lignes identiques peuvent correspondre à deux articles distincts au même prix sur une même facture. Le passage en valeur absolue des annulations (conservé par cohérence avec les fichiers de référence) gonfle le montant total d'environ **15 %**.

2. **Exploration de la base clients** : la base nettoyée compte **4 372 clients** dans 37 pays (~22 000 factures, soit ~18 lignes par facture en moyenne). Le Royaume-Uni représente environ **90 % des clients** et un peu plus de **80 % du chiffre d'affaires**. La hausse de fin d'année (septembre–novembre 2011) est tirée par le nombre de clients actifs plutôt que par la dépense moyenne par client (stable entre 570 et 780). Décembre 2011 s'arrête au 9 du mois.

3. **Indicateurs RFM** (au 9 décembre 2011) : la médiane de récence est de **49 jours**, celle de fréquence de **42 lignes** (avec quelques profils grossistes dépassant 1 000 lignes) et celle de montant autour de **680**. La fréquence (en lignes) et le montant sont fortement corrélés en rangs (Spearman ≈ 0,78). Environ **30 % des clients** n'ont passé qu'une seule commande.

4. **Segmentation K-means** : un K-means univarié en 4 classes est appliqué sur chaque indicateur, puis converti en score global (0 à 8). En raison des valeurs extrêmes, près de 90 % des clients obtiennent un score de 0 en fréquence et ~99 % en montant : pour **88 % de la base**, le score RFM global se résume donc uniquement à la récence.

### Synthèse des segments

| Segment | Score RFM | Effectif approx. | Récence médiane | Part du montant total |
| :--- | :---: | :---: | :---: | :---: |
| **Valeur faible** | 0 à 2 | ~2 100 clients | ~150 jours | — |
| **Valeur moyenne** | 3 à 4 | ~2 200 clients | ~17 jours | — |
| **Valeur élevée** | 5 et plus | ~45 clients (~1 %) | Très récente | ~28 % *(gonflée par les annulations)* |

*Note sur les artefacts : le passage en valeur absolue des retours crée deux faux gros clients, le `12346` (dépense nette nulle, affiché à 154 367,20) et le `16446` (dépense nette de 2,90, affiché à 336 942,10 et classé à tort dans le segment « Valeur élevée »).*

## Méthode et limites

- Les lignes sans `CustomerID` sont exclues.
- Les montants négatifs sont convertis en valeurs absolues afin de rester
  cohérent avec les tables intermédiaires fournies. Ce choix peut surestimer
  les dépenses lorsque les montants correspondent à des annulations.
- La fréquence mesure le nombre de lignes d'achat, et non le nombre de
  factures distinctes.
- Les indicateurs sont regroupés séparément par K-means à quatre classes. Les
  distributions très asymétriques produisent des groupes de tailles inégales.
- Les segments obtenus sont descriptifs : ils ne prédisent pas le comportement
  futur des clients et n'ont pas été validés sur une période distincte.

Les résultats suggèrent que la récence permet de distinguer une grande partie 
des clients, tandis qu’un petit groupe concentre une part importante des montants enregistrés.
Avant d'utiliser ces segments pour décider d'actions commerciales, il faudrait
recalculer les montants nets des retours, mesurer la fréquence par facture et
évaluer la stabilité des segments sur une période ultérieure.

## Pistes d'amélioration

- **Montants nets** : conserver le signe des annulations (ou exclure les commandes annulées) pour éliminer les artefacts comme les clients `12346` et `16446`.
- **Fréquence par commande** : compter les factures distinctes (`InvoiceNo.nunique()`) plutôt que les lignes d'articles.
- **Traitement de l'asymétrie** : appliquer une transformation logarithmique avant le K-means, ou construire les scores par quantiles pour obtenir des classes équilibrées.
- **Clustering multivarié** : standardiser les trois variables transformées et appliquer un K-means conjointement dans l'espace RFM plutôt qu'axe par axe.

## Source des données

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5BW33
