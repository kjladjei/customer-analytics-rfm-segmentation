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

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python analyse_client_rfm.py
```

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

*La hausse de fin d'année est visible, mais les montants sont affectés par le
traitement des annulations décrit dans les limites.*

L'inertie relative diminue avec le nombre de classes, sans faire apparaître de
coude net. Le choix de quatre classes reste un compromis exploratoire plutôt
qu'un seuil démontré par le graphique.

![Inertie relative selon le nombre de classes](figures/inertie_kmeans.png)

La figure RFM met en évidence des segments distincts, mais aussi le rôle
important de la récence et le déséquilibre des montants et des fréquences.

![Visualisation des segments selon les indicateurs RFM](figures/segments_rfm.png)

*Les axes de fréquence et de montant sont logarithmiques pour rendre visibles
les clients moins dépensiers et moins fréquents.*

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

Les résultats suggèrent que la récence distingue une grande partie des clients,
tandis qu'un petit groupe concentre une part importante des montants enregistrés.
Avant d'utiliser ces segments pour décider d'actions commerciales, il faudrait
recalculer les montants nets des retours, mesurer la fréquence par facture et
évaluer la stabilité des segments sur une période ultérieure.

## Source des données

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5BW33
