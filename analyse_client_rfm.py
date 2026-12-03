"""Analyse client : des transactions brutes à la segmentation RFM.

Ce script analyse un jeu de données transactionnel issu d'une boutique en
ligne, en quatre étapes séquentielles :

1. nettoyage du jeu de données transactionnel ;
2. exploration de la base clients ;
3. calcul des indicateurs RFM (récence, fréquence, montant) ;
4. segmentation des clients par K-means.

Le script est placé à la racine du dépôt et se lance avec
`python analyse_client_rfm.py`. Les chemins vers `data/` et `figures/` sont
calculés depuis son emplacement.

Chaque étape relit le fichier exporté par la précédente : l'étape 1 réécrit
`data/customer_dataset.csv` et l'étape 3 réécrit `data/user_dataset.csv`.
Les graphiques sont exportés en PNG dans `figures/` sans ouvrir de fenêtre.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans

# Dossier des données, défini à partir de l'emplacement du script
RACINE = Path(__file__).resolve().parent
DATA_DIR = RACINE / "data"
FIGURES_DIR = RACINE / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# Affichage des tableaux dans le terminal sans coupure des colonnes
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 120)

def fmt(x, dec=2):
    """Affiche un nombre au format français (espace pour les milliers, virgule décimale)."""
    return f"{x:,.{dec}f}".replace(",", " ").replace(".", ",")


def pct(x, dec=1):
    """Affiche une proportion en pourcentage au format français."""
    return f"{x * 100:.{dec}f} %".replace(".", ",")




# # Étape 1 – Nettoyage du jeu de données transactionnel
#
# Les données proviennent d'une boutique en ligne basée au Royaume-Uni, qui
# vend surtout des articles cadeaux, et couvrent la période du 1er décembre
# 2010 au 9 décembre 2011. Il s'agit d'une version simplifiée du jeu de données
# public *Online Retail* (UCI Machine Learning Repository). Chaque ligne
# correspond à une ligne de facture. L'objectif ici est simple : vérifier la
# qualité des données, corriger ce qui doit l'être, documenter ce qui ne peut
# pas l'être, puis exporter une table propre (`data/customer_dataset.csv`) qui
# servira de base aux étapes suivantes.

# Le fichier contient cinq colonnes :
#
# - **CustomerID** : identifiant du client ;
# - **InvoiceNo** : numéro de facture ;
# - **AmountSpent** : montant de la ligne ;
# - **InvoiceDate** : date et heure de la transaction ;
# - **Country** : pays depuis lequel la commande a été passée.
#
# Par rapport au jeu d'origine, les colonnes produit, quantité et prix unitaire
# ont disparu, remplacées par le seul montant de la ligne : on sait combien
# chaque client a dépensé, mais pas ce qu'il a acheté.

# ## Chargement des données

# Lecture du fichier brut (low_memory=False évite une inférence de types par blocs)
transaction_df = pd.read_csv(DATA_DIR / "transaction_dataset.csv", low_memory=False)

# Aperçu des cinq premières lignes
print(transaction_df.head())

# Dimensions du jeu de données
print(f"{transaction_df.shape[0]} lignes, {transaction_df.shape[1]} colonnes")

# ## Valeurs manquantes

# Nombre de valeurs manquantes par colonne
print(transaction_df.isnull().sum())

# Part des lignes sans identifiant client
part_sans_id = transaction_df["CustomerID"].isnull().mean()
print(f"Lignes sans CustomerID : {pct(part_sans_id)}")

# Seule la colonne `CustomerID` contient des valeurs manquantes, mais elles
# concernent environ un quart des lignes. Une imputation n'aurait pas de sens :
# on ne peut pas deviner quel client a passé une commande, et remplacer
# l'identifiant par une valeur arbitraire créerait un faux client.
#
# Comme toute la suite du projet raisonne au niveau du client, je supprime ces
# lignes. Il faut garder en tête la conséquence : les montants analysés par la
# suite ne représentent pas le chiffre d'affaires total de la boutique, mais
# seulement celui des achats rattachés à un client identifié.

# Suppression des lignes sans identifiant client
transaction_df = transaction_df.dropna(subset=["CustomerID"])

# Vérification
print(transaction_df.isnull().sum())

# ## Types des colonnes

# Résumé des types et du nombre de valeurs non nulles
transaction_df.info()

# Trois conversions sont nécessaires :
#
# - `InvoiceNo` est lu comme du texte alors que tous les numéros sont
#   numériques ;
# - `InvoiceDate` est lu comme du texte, ce qui empêche tout calcul de durée ;
# - `CustomerID` est stocké en flottant uniquement à cause des valeurs
#   manquantes présentes au chargement : maintenant qu'elles ont disparu, on
#   peut le repasser en entier.
#
# `Country` est déjà une colonne de texte et n'a pas besoin d'être modifiée.

# Numéro de facture : conservation du texte (trois valeurs sont alphanumériques)
transaction_df["InvoiceNo"] = transaction_df["InvoiceNo"].astype("string")

# Date de facture : texte -> datetime
transaction_df["InvoiceDate"] = pd.to_datetime(transaction_df["InvoiceDate"])

# Identifiant client : flottant -> entier
transaction_df["CustomerID"] = transaction_df["CustomerID"].astype(int)

# Contrôle des types après conversion
print(transaction_df.dtypes)

print(transaction_df.head())

# ## Contrôle des valeurs numériques

# Statistiques descriptives du montant
print(transaction_df["AmountSpent"].describe())

# La colonne `AmountSpent` contient des montants négatifs, et le minimum (−168
# 469,60) est exactement l'opposé du maximum. Avant de décider quoi en faire,
# il faut comprendre d'où ils viennent.

# Lignes à montant négatif
negatifs = transaction_df[transaction_df["AmountSpent"] < 0]
print(f"Lignes négatives : {len(negatifs)}")
print(f"Clients concernés : {negatifs['CustomerID'].nunique()}")
print(f"Somme des montants négatifs : {fmt(negatifs['AmountSpent'].sum())}")

# Les montants les plus importants, en valeur absolue
print(transaction_df[transaction_df["AmountSpent"].abs() > 30000])

# Chacun des trois plus gros montants négatifs est l'image exacte d'un achat
# enregistré quelques minutes plus tôt pour le même client. Il s'agit donc
# d'annulations ou de retours, et non d'erreurs de saisie. Dans le jeu
# d'origine, les factures d'annulation sont repérées par un numéro commençant
# par la lettre C ; ce préfixe a disparu dans cette version, ce qui explique
# que tous les numéros soient numériques, et seul le signe du montant permet
# encore de les identifier.
#
# L'exercice d'origine remplace les montants négatifs par leur valeur absolue.
# Je conserve ce traitement pour rester cohérent avec les fichiers
# intermédiaires fournis (`customer_dataset.csv` et `user_dataset.csv`), mais
# il pose un vrai problème : un achat annulé est compté deux fois au lieu de
# zéro. Par exemple, le client 12346 a acheté puis annulé une commande de 77
# 183,60 ; après ce traitement, il apparaît comme ayant dépensé 154 367,20. Je
# mesure l'effet global ci-dessous ; ce biais est repris dans les limites du
# projet (voir le README).

# Montant total avant et après passage en valeur absolue
total_net = transaction_df["AmountSpent"].sum()
transaction_df["AmountSpent"] = transaction_df["AmountSpent"].abs()
total_abs = transaction_df["AmountSpent"].sum()

print(f"Total net (retours déduits) : {fmt(total_net)}")
print(f"Total après valeur absolue  : {fmt(total_abs)}")
print(f"Écart                       : +{pct(total_abs / total_net - 1)}")

print(transaction_df["AmountSpent"].describe())

# Le passage en valeur absolue gonfle le montant total d'environ 15 %. L'effet
# n'est pas réparti uniformément : il touche surtout quelques clients ayant
# annulé de très grosses commandes, ce qui se retrouvera dans le calcul du
# montant à l'étape 3.
#
# Il reste aussi quelques lignes à montant nul, trop peu nombreuses pour peser
# sur les résultats ; je les laisse en l'état.

# ## Lignes en double

# Nombre de lignes strictement identiques
print(f"Lignes en double : {transaction_df.duplicated().sum()}")

# Le nombre de doublons est élevé, mais je ne les supprime pas. Sans colonne
# produit, deux lignes identiques peuvent très bien correspondre à deux
# articles différents vendus au même prix sur la même facture. Supprimer ces
# lignes ferait disparaître des achats réels ; les garder peut au pire en
# compter quelques-uns en trop. Faute d'information pour trancher, la seconde
# option me paraît la moins risquée.

# ## Export de la table nettoyée

# Sauvegarde de la table nettoyée pour les étapes suivantes
transaction_df.to_csv(DATA_DIR / "customer_dataset.csv", header=True, index=False)

print(f"Table exportée : {transaction_df.shape[0]} lignes, "
      f"{transaction_df['CustomerID'].nunique()} clients")

# ## Bilan
#
# La table nettoyée conserve environ trois quarts des lignes d'origine, toutes
# rattachées à un client identifié et avec des types corrects. Deux choix
# pèsent sur la suite :
#
# - la suppression des lignes sans `CustomerID`, qui restreint l'analyse aux
#   clients identifiés ;
# - le passage en valeur absolue des montants négatifs, qui surestime la
#   dépense des clients ayant annulé des commandes.
#
# L'étape 2 part de cette table pour décrire la clientèle : répartition
# géographique, évolution du chiffre d'affaires et nombre de clients actifs par
# mois.



# # Étape 2 – Exploration de la base clients
#
# Après le nettoyage de l'étape 1, on dispose d'une table de lignes de factures
# toutes rattachées à un client. Avant de calculer des indicateurs par client,
# je cherche ici à avoir une vue d'ensemble de la clientèle :
#
# - combien de clients, de factures et de pays ;
# - comment les clients se répartissent géographiquement ;
# - comment évoluent le chiffre d'affaires et le nombre de clients actifs d'un
#   mois à l'autre.
#
# Rappel : les montants ont été passés en valeur absolue à l'étape 1, ce qui
# surestime certains mois. J'y reviens au moment de l'analyse mensuelle.

# Lecture de la table nettoyée, en interprétant directement la colonne de date
customer_df = pd.read_csv(DATA_DIR / "customer_dataset.csv", parse_dates=["InvoiceDate"])

print(customer_df.head())

print(f"{customer_df.shape[0]} lignes, {customer_df.shape[1]} colonnes")

# ## Ordres de grandeur

# Nombre de valeurs distinctes par colonne
print(customer_df.nunique())

# La base compte 4 372 clients répartis dans 37 pays. On observe aussi environ
# 22 000 factures distinctes pour plus de 400 000 lignes : une facture regroupe
# en moyenne un peu plus de 18 lignes. Une ligne correspond donc à un article
# d'une commande, et non à une commande entière. Ce point compte pour l'étape
# 3, où la « fréquence » d'achat sera calculée.
#
# La liste des pays contient aussi des valeurs qui ne sont pas des pays au sens
# strict (`European Community`, `Unspecified`, `Channel Islands`). Je les garde
# telles quelles, car elles concernent très peu de clients.

# Clients associés à plusieurs pays
nb_pays_par_client = customer_df.groupby("CustomerID")["Country"].nunique()
print(f"Clients rattachés à plus d'un pays : {(nb_pays_par_client > 1).sum()}")

# Huit clients apparaissent sous plus d'un pays. C'est négligeable, mais cela
# signifie qu'un comptage de clients par pays donne un total légèrement
# supérieur à 4 372.
#
# ## Répartition géographique des clients

# Nombre de clients distincts par pays, trié par ordre décroissant
df_country = customer_df.groupby("Country")[["CustomerID"]].nunique()
df_country.columns = ["no_of_customers"]
df_country = df_country.sort_values("no_of_customers", ascending=False)

print(df_country.head(10))

ax = df_country.plot(kind="bar", figsize=(18, 6), legend=False)
ax.set_title("Nombre de clients par pays")
ax.set_xlabel("Pays")
ax.set_ylabel("Nombre de clients")
plt.savefig(FIGURES_DIR / "clients_par_pays.png", dpi=150, bbox_inches="tight")
plt.close()

# Part du Royaume-Uni dans les clients et dans le chiffre d'affaires
part_clients_uk = df_country.loc["United Kingdom", "no_of_customers"] / customer_df["CustomerID"].nunique()
ca_par_pays = customer_df.groupby("Country")["AmountSpent"].sum()
part_ca_uk = ca_par_pays["United Kingdom"] / ca_par_pays.sum()

print(f"Part des clients au Royaume-Uni : {pct(part_clients_uk)}")
print(f"Part du chiffre d'affaires au Royaume-Uni : {pct(part_ca_uk)}")

# Le graphique est écrasé par le Royaume-Uni, qui regroupe environ 90 % des
# clients et un peu plus de 80 % du chiffre d'affaires. Viennent ensuite
# l'Allemagne et la France, loin derrière avec moins d'une centaine de clients
# chacune. Le reste de la clientèle est surtout européen.
#
# Ce que ces données permettent d'affirmer s'arrête là. On peut supposer que la
# boutique, basée au Royaume-Uni, vend d'abord sur son marché domestique, mais
# aucune variable ne renseigne sur les dépenses marketing, les frais de
# livraison ou la langue du site : il serait hasardeux d'expliquer cette
# répartition, et encore plus d'en tirer une recommandation d'investissement.
# Le fait que la part du Royaume-Uni soit plus faible en chiffre d'affaires
# qu'en nombre de clients suggère en revanche que les clients étrangers
# dépensent en moyenne davantage, ce qui pourrait être creusé.
#
# ## Évolution mensuelle du chiffre d'affaires

# Mois de facturation au format AAAA-MM
customer_df["InvoiceYearMonth"] = customer_df["InvoiceDate"].dt.strftime("%Y-%m")

# Chiffre d'affaires par mois
df_revenue = customer_df.groupby("InvoiceYearMonth")[["AmountSpent"]].sum()

print(df_revenue)

ax = df_revenue.plot(kind="line", figsize=(18, 6), legend=False, marker="o")
ax.set_title("Chiffre d'affaires mensuel")
ax.set_xlabel("Mois")
ax.set_ylabel("Montant total")
plt.savefig(FIGURES_DIR / "ca_mensuel.png", dpi=150, bbox_inches="tight")
plt.close()

# De janvier à août 2011, le chiffre d'affaires oscille entre 450 000 et 720
# 000 environ par mois, sans tendance claire, puis il augmente nettement de
# septembre à novembre. Avec une seule année d'historique, on ne peut pas
# affirmer qu'il s'agit d'une saisonnalité, mais une hausse avant les fêtes de
# fin d'année serait cohérente pour une boutique de ce type.
#
# La chute de décembre 2011 demande une vérification avant toute
# interprétation.

# Dernière date présente dans les données
print(customer_df["InvoiceDate"].max())

# Les données s'arrêtent le 9 décembre 2011 : le dernier mois ne couvre que
# neuf jours, la baisse est donc un effet de la période d'observation et non
# une perte de clients.
#
# En revanche, ces neuf jours pèsent déjà plus de la moitié du chiffre
# d'affaires de novembre, ce qui est beaucoup. Les plus grosses lignes du mois
# expliquent en partie ce niveau :

# Les plus grosses lignes de décembre 2011
print(customer_df[customer_df["InvoiceYearMonth"] == "2011-12"].nlargest(3, "AmountSpent"))

# On retrouve la commande de 168 469,60 passée puis annulée le 9 décembre par
# le client 16446 (voir l'étape 1). Avec le passage en valeur absolue, elle est
# comptée deux fois alors qu'elle n'a rien rapporté : à elle seule, elle
# représente près de la moitié du montant affiché pour décembre. C'est une
# bonne illustration de la limite introduite au nettoyage.
#
# ## Clients actifs par mois

# Nombre de clients distincts ayant acheté au moins une fois dans le mois
df_monthly_active = customer_df.groupby("InvoiceYearMonth")[["CustomerID"]].nunique()
df_monthly_active.columns = ["no_of_unique_customers"]

print(df_monthly_active)

ax = df_monthly_active.plot(kind="bar", figsize=(18, 6), legend=False)
ax.set_title("Nombre de clients actifs par mois")
ax.set_xlabel("Mois")
ax.set_ylabel("Clients actifs")
plt.savefig(FIGURES_DIR / "clients_actifs_mensuels.png", dpi=150, bbox_inches="tight")
plt.close()

# Lien entre chiffre d'affaires et clients actifs, et dépense moyenne par client actif
mensuel = df_revenue.join(df_monthly_active)
mensuel["montant_par_client_actif"] = mensuel["AmountSpent"] / mensuel["no_of_unique_customers"]

correlation = mensuel["AmountSpent"].corr(mensuel["no_of_unique_customers"])
print(f"Corrélation CA / clients actifs : {correlation:.2f}".replace(".", ","))
print(mensuel["montant_par_client_actif"].round(0))

# Le nombre de clients actifs suit à peu près la même courbe que le chiffre
# d'affaires, avec un pic en novembre 2011. La corrélation entre les deux
# séries est forte, mais elle porte sur seulement 13 points et elle est en
# partie mécanique : plus il y a d'acheteurs dans un mois, plus le total vendu
# augmente.
#
# La dépense moyenne par client actif reste comprise entre 570 et 780 environ
# sur la plupart des mois, alors que le nombre de clients actifs fait plus que
# doubler entre janvier et novembre. La hausse de fin d'année semble donc venir
# surtout de clients plus nombreux, plutôt que de paniers plus élevés. Janvier
# et décembre 2011 font exception, pour la même raison : ce sont les deux mois
# où les grosses commandes annulées des clients 12346 et 16446 sont comptées
# deux fois.
#
# ## Bilan et transition
#
# Cette exploration donne le cadre général : une clientèle très majoritairement
# britannique, un chiffre d'affaires en hausse sur la fin de l'année 2011 et
# une activité portée par le nombre de clients actifs. Ces indicateurs restent
# agrégés ; ils ne disent pas quels clients sont réguliers, lesquels ont cessé
# d'acheter, ni lesquels pèsent le plus.
#
# L'étape 3 passe donc au niveau du client, en calculant pour chacun sa
# récence, sa fréquence et son montant d'achat.



# # Étape 3 – Calcul des indicateurs RFM
#
# L'exploration de l'étape 2 est restée agrégée (par pays, par mois). Pour
# hiérarchiser les clients, il faut changer d'unité d'analyse et passer d'une
# table de lignes de factures à une table avec une ligne par client. Je calcule
# pour chacun les trois indicateurs classiques de l'analyse RFM :
#
# - **Récence** : nombre de jours écoulés depuis son dernier achat ;
# - **Fréquence** : nombre d'achats enregistrés (ici, de lignes d'achat) ;
# - **Montant** : somme dépensée sur toute la période.
#
# La table obtenue est exportée dans `data/user_dataset.csv` et sert d'entrée à
# la segmentation de l'étape 4. Les noms de colonnes restent en anglais
# (`Recency`, `Frequency`, `Revenue`) pour rester compatibles avec ce fichier.

# Lecture de la table nettoyée à l'étape 1
customer_df = pd.read_csv(DATA_DIR / "customer_dataset.csv", parse_dates=["InvoiceDate"])

print(f"{customer_df.shape[0]} lignes, {customer_df['CustomerID'].nunique()} clients")
print(customer_df.head())

# ## Récence
#
# Je prends comme date d'observation la dernière date présente dans les
# données, soit le 9 décembre 2011, et je calcule pour chaque client le nombre
# de jours entre son dernier achat et cette date. Un client ayant acheté le 1er
# décembre 2011 a donc une récence de 8 jours.
#
# Pour isoler le dernier achat de chaque client, je trie la table par date puis
# je ne garde que la dernière ligne de chaque `CustomerID`.

# Tri chronologique, puis conservation de la dernière ligne de chaque client
customer_df = customer_df.sort_values("InvoiceDate")
user_df = customer_df.drop_duplicates("CustomerID", keep="last").reset_index(drop=True)

# Récence : écart entre la date d'observation et la date du dernier achat
date_observation = user_df["InvoiceDate"].max()
user_df["Recency"] = (date_observation - user_df["InvoiceDate"]).dt.days

# On ne garde que l'identifiant et la récence
user_df = user_df[["CustomerID", "Recency"]]

print(f"Date d'observation : {date_observation}")
print(user_df.head())

# `.dt.days` ne garde que le nombre de jours entiers : un achat effectué la
# veille au soir peut donc avoir une récence de 0. Pour un indicateur qui sera
# ensuite regroupé en quatre classes, cette approximation n'a pas d'incidence
# notable.

plt.hist(user_df["Recency"], bins=30)
plt.title("Distribution de la récence")
plt.xlabel("Jours depuis le dernier achat")
plt.ylabel("Nombre de clients")
plt.savefig(FIGURES_DIR / "distribution_recence.png", dpi=150, bbox_inches="tight")
plt.close()

print(user_df["Recency"].describe())

# Part des clients ayant acheté dans les 50 derniers jours
print(f"Clients actifs sur les 50 derniers jours : {(user_df['Recency'] <= 50).mean() * 100:.0f} %")

# La distribution est très asymétrique : beaucoup de clients ont acheté
# récemment, puis la courbe décroît lentement jusqu'à un peu plus d'un an. La
# médiane est de 49 jours, ce qui veut dire qu'environ la moitié des clients
# ont acheté dans les 50 derniers jours. L'autre moitié n'est pas revenue
# depuis plus longtemps, et une partie de ces clients n'a probablement acheté
# qu'une seule fois en début de période. C'est précisément ce que la
# segmentation devra distinguer.
#
# ## Fréquence
#
# Je compte le nombre de lignes de la table nettoyée pour chaque client, comme
# dans l'exercice d'origine.

# Nombre de lignes par client
df_frequency = customer_df["CustomerID"].value_counts().reset_index()
df_frequency.columns = ["CustomerID", "Frequency"]

# Ajout à la table client
user_df = pd.merge(user_df, df_frequency, on="CustomerID")
print(user_df.head())

# Comme vu à l'étape 2, une ligne correspond à un article et non à une
# commande. Cette « fréquence » mesure donc plutôt le volume d'articles achetés
# que le nombre de visites. Je vérifie ci-dessous à quel point elle s'écarte du
# nombre de factures distinctes, qui serait une définition plus proche du sens
# habituel.

# Nombre de factures distinctes par client, pour comparaison
nb_factures = customer_df.groupby("CustomerID")["InvoiceNo"].nunique().rename("NbFactures")
comparaison = user_df.merge(nb_factures, on="CustomerID")

print(comparaison[["Frequency", "NbFactures"]].describe().round(1))
print()
part_une_facture = (comparaison["NbFactures"] == 1).mean()
print(f"Clients n'ayant passé qu'une seule commande : {part_une_facture * 100:.0f} %")
print("Corrélation de Spearman :",
      f"{comparaison['Frequency'].corr(comparaison['NbFactures'], method='spearman'):.2f}".replace(".", ","))

# Les deux mesures sont assez liées (corrélation de rang d'environ 0,73) mais
# ne se confondent pas : environ 30 % des clients n'ont passé qu'une seule
# commande, alors que leur « fréquence » peut dépasser 200 lignes. Je garde la
# définition de l'exercice pour rester compatible avec `user_dataset.csv`, mais
# le nombre de factures serait un choix plus juste dans une version révisée.

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

axes[0].hist(user_df["Frequency"], bins=100)
axes[0].set_title("Distribution de la fréquence")
axes[0].set_xlabel("Nombre de lignes d'achat")
axes[0].set_ylabel("Nombre de clients")

axes[1].hist(user_df["Frequency"], bins=100)
axes[1].set_yscale("log")
axes[1].set_title("Même distribution, axe vertical logarithmique")
axes[1].set_xlabel("Nombre de lignes d'achat")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "distribution_frequence.png", dpi=150, bbox_inches="tight")
plt.close()

print(user_df["Frequency"].describe())

# Clients aux fréquences extrêmes
print(f"Clients avec plus de 1 000 lignes : {(user_df['Frequency'] > 1000).sum()}")
print(user_df.nlargest(5, "Frequency"))

# La moitié des clients ont au plus 42 lignes d'achat et les trois quarts au
# plus 102, mais quelques clients dépassent largement le millier (jusqu'à près
# de 8 000). Sur l'histogramme en échelle linéaire, ils sont invisibles ;
# l'échelle logarithmique les fait apparaître. Ces profils ressemblent
# davantage à des revendeurs qu'à des particuliers, ce qui est cohérent avec la
# description du jeu d'origine, selon laquelle une bonne partie des clients
# sont des grossistes. Je ne les retire pas, car ce sont de vrais clients, mais
# ils pèseront lourd dans le K-means de l'étape 4.
#
# ## Montant
#
# Le montant correspond à la somme de `AmountSpent` pour chaque client.

# Montant total dépensé par client
df_amount = customer_df.groupby("CustomerID")["AmountSpent"].sum().reset_index()
df_amount = df_amount.rename(columns={"AmountSpent": "Revenue"})

# Ajout à la table client
user_df = pd.merge(user_df, df_amount, on="CustomerID")
print(user_df.head())

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

axes[0].hist(user_df["Revenue"], bins=100)
axes[0].set_title("Distribution du montant")
axes[0].set_xlabel("Montant total dépensé")
axes[0].set_ylabel("Nombre de clients")

axes[1].hist(user_df["Revenue"], bins=100)
axes[1].set_yscale("log")
axes[1].set_title("Même distribution, axe vertical logarithmique")
axes[1].set_xlabel("Montant total dépensé")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "distribution_montant.png", dpi=150, bbox_inches="tight")
plt.close()

print(user_df["Revenue"].describe())

# Clients aux montants les plus élevés
print(user_df.nlargest(6, "Revenue"))

# Même constat que pour la fréquence : une médiane autour de 680, mais une
# poignée de clients au-delà de 50 000. Deux lignes de ce classement méritent
# attention :
#
# - le client **16446**, premier du classement, affiche 336 942,10 avec
#   seulement 4 lignes, dont 336 939,20 proviennent de la commande de 168
#   469,60 achetée puis annulée le 9 décembre (étape 1). En dehors de cet
#   aller-retour, il n'a dépensé que 2,90 ;
# - le client **12346**, sixième, affiche 154 367,20 pour deux lignes : un
#   achat de 77 183,60 et son annulation. Sa dépense nette est nulle.
#
# Ces deux clients ne sont donc pas de gros acheteurs : leurs montants sont des
# artefacts du passage en valeur absolue. Je les laisse dans la table pour ne
# pas modifier le fichier de référence, mais je les signale, car ils vont se
# retrouver dans les classes de montant les plus élevées à l'étape suivante.
#
# ## Corrélation entre les trois indicateurs
#
# Avant de segmenter, je vérifie si les trois indicateurs apportent une
# information distincte. J'utilise à la fois la corrélation de Pearson et celle
# de Spearman, la seconde étant moins sensible aux valeurs extrêmes observées
# plus haut.

rfm = user_df[["Recency", "Frequency", "Revenue"]]

print("Pearson")
print(rfm.corr(method="pearson").round(2))
print()
print("Spearman")
print(rfm.corr(method="spearman").round(2))

# Les deux méthodes donnent des résultats assez différents. En Pearson, les
# corrélations sont faibles à modérées ; en Spearman, elles sont nettement plus
# fortes (environ 0,78 entre fréquence et montant, environ −0,5 entre récence
# et les deux autres). L'écart vient des valeurs extrêmes, qui écrasent la
# corrélation linéaire.
#
# En termes de rangs, les clients qui achètent souvent sont aussi ceux qui
# dépensent le plus et ceux qui sont venus le plus récemment, ce qui est
# intuitif. La fréquence et le montant sont donc en partie redondants : en les
# additionnant dans un score global à l'étape 4, on donne implicitement plus de
# poids à la dimension « volume d'achat » qu'à la récence.
#
# ## Export

# Sauvegarde de la table client pour l'étape de segmentation
user_df.to_csv(DATA_DIR / "user_dataset.csv", header=True, index=False)

print(f"Table exportée : {user_df.shape[0]} clients, colonnes {list(user_df.columns)}")

# ## Bilan et transition
#
# On dispose maintenant d'une ligne par client avec trois indicateurs
# comparables d'un client à l'autre. Trois points sont à garder en tête pour la
# suite :
#
# - les distributions de la fréquence et du montant sont très asymétriques,
#   avec quelques valeurs extrêmes ;
# - la « fréquence » compte des lignes d'articles et non des commandes ;
# - deux des plus gros montants sont des artefacts liés aux annulations.
#
# L'étape 4 transforme ces indicateurs en scores, puis en segments de clients.



# # Étape 4 – Segmentation des clients par K-means
#
# Dernière étape : transformer les trois indicateurs RFM de l'étape 3 en
# segments de clients. La méthode reprend celle de l'exercice :
#
# 1. pour chaque indicateur pris séparément, on regroupe les clients en quatre
#    classes avec l'algorithme K-means ;
# 2. on ordonne ces classes pour obtenir un score de 0 à 3 (3 étant le
#    meilleur) ;
# 3. on additionne les trois scores pour obtenir un score global de 0 à 9 ;
# 4. on découpe ce score global en trois segments : valeur faible, moyenne et
#    élevée.
#
# Le K-means cherche à former des groupes de points proches les uns des autres,
# en minimisant la somme des distances au carré entre chaque point et le centre
# de son groupe. L'image `assets/kmeans_clustering.png` illustre le principe
# sur un exemple en deux dimensions.
#
# Ici, chaque K-means ne travaille que sur une seule variable à la fois : il
# revient donc à chercher trois seuils de découpage le long d'un axe.

# Lecture de la table RFM produite à l'étape 3
user_df = pd.read_csv(DATA_DIR / "user_dataset.csv")

print(f"{user_df.shape[0]} clients")
print(user_df.head())

# ## Choix du nombre de classes
#
# L'exercice fixe quatre classes sans justification. Avant de le suivre, je
# regarde comment évolue l'inertie (la somme des distances au carré entre
# chaque client et le centre de sa classe) quand on augmente le nombre de
# classes. Pour comparer les trois variables, qui n'ont pas la même échelle,
# l'inertie est rapportée à sa valeur pour une seule classe.

# Libellés en français pour les graphiques
libelles = {"Recency": "Récence (jours)", "Frequency": "Fréquence (lignes d'achat)", "Revenue": "Montant"}

nb_classes = range(1, 9)
fig, ax = plt.subplots(figsize=(8, 4))

for colonne in ["Recency", "Frequency", "Revenue"]:
    inerties = [
        KMeans(n_clusters=k, n_init=10, random_state=42).fit(user_df[[colonne]]).inertia_
        for k in nb_classes
    ]
    ax.plot(nb_classes, [i / inerties[0] for i in inerties], marker="o", label=libelles[colonne])

ax.set_title("Inertie relative selon le nombre de classes")
ax.set_xlabel("Nombre de classes")
ax.set_ylabel("Inertie / inertie avec 1 classe")
ax.legend()
plt.savefig(FIGURES_DIR / "inertie_kmeans.png", dpi=150, bbox_inches="tight")
plt.close()

# Il n'y a pas de coude net, ce qui est fréquent en une dimension. Pour les
# trois variables, l'essentiel du gain est obtenu entre 1 et 3 ou 4 classes ;
# au-delà, chaque classe supplémentaire ne réduit plus l'inertie que de
# quelques points. Retenir quatre classes est donc un choix raisonnable, que je
# garde aussi pour rester comparable avec l'exercice.
#
# ## Fonction de mise en ordre des classes
#
# Les numéros attribués par le K-means (0, 1, 2, 3) sont arbitraires : la
# classe 0 n'est pas forcément celle des plus petites valeurs, et la
# numérotation peut changer d'une exécution à l'autre. Pour en faire un score,
# je trie les classes selon la moyenne de la variable, puis j'utilise le rang
# obtenu comme score.
#
# Pour la fréquence et le montant, un client a un meilleur score quand la
# valeur est élevée (tri croissant). Pour la récence, c'est l'inverse : un
# client venu récemment est un meilleur client, donc les classes sont triées
# par moyenne décroissante.

def order_cluster(cluster_name, column_name, df, ascending):
    """Remplace les numéros de classes du K-means par un score ordonné.

    Les classes sont triées selon la moyenne de `column_name` ; leur rang
    devient le score (colonne `<column_name>Score`), et la colonne des
    numéros de classes bruts est supprimée.
    """
    # Moyenne de la variable dans chaque classe, triée dans l'ordre voulu
    df_new = df.groupby(cluster_name)[column_name].mean().reset_index()
    df_new = df_new.sort_values(by=column_name, ascending=ascending).reset_index(drop=True)

    # Le rang de chaque classe après le tri devient son score
    new_column = column_name + "Score"
    df_new[new_column] = df_new.index

    # Ajout du score à la table d'origine et suppression du numéro de classe brut
    df_final = pd.merge(df, df_new[[cluster_name, new_column]], on=cluster_name)
    df_final = df_final.drop(columns=cluster_name)

    return df_final

# Le modèle est créé une seule fois et réentraîné sur chaque variable. Je fixe
# `random_state` pour que les résultats soient reproductibles : sans cela,
# l'initialisation aléatoire du K-means peut donner des classes légèrement
# différentes d'une exécution à l'autre.

kmeans = KMeans(n_clusters=4, n_init=10, random_state=42)

# ## Score de récence

# Classes de récence, puis conversion en score (tri décroissant : récence faible = score élevé)
user_df["RecencyCluster"] = kmeans.fit_predict(user_df[["Recency"]])
df_user = order_cluster("RecencyCluster", "Recency", user_df, ascending=False)

print(df_user.groupby("RecencyScore")["Recency"].describe())

ax = df_user["RecencyScore"].value_counts().sort_index().plot.bar()
ax.set_title("Nombre de clients par score de récence")
ax.set_xlabel("Score de récence")
ax.set_ylabel("Nombre de clients")
plt.savefig(FIGURES_DIR / "scores_recence.png", dpi=150, bbox_inches="tight")
plt.close()

# Les seuils obtenus sont lisibles : le score 3 regroupe les clients ayant
# acheté dans les 50 derniers jours, le score 2 ceux dont le dernier achat date
# de 51 à 135 jours, le score 1 de 136 à 249 jours, et le score 0 de 250 jours
# ou plus, soit plus de huit mois. Les classes sont de tailles inégales, mais
# aucune n'est marginale.
#
# ## Score de fréquence

# Classes de fréquence, puis conversion en score (tri croissant)
df_user["FrequencyCluster"] = kmeans.fit_predict(df_user[["Frequency"]])
df_user = order_cluster("FrequencyCluster", "Frequency", df_user, ascending=True)

print(df_user.groupby("FrequencyScore")["Frequency"].describe())

ax = df_user["FrequencyScore"].value_counts().sort_index().plot.bar()
ax.set_title("Nombre de clients par score de fréquence")
ax.set_xlabel("Score de fréquence")
ax.set_ylabel("Nombre de clients")
plt.savefig(FIGURES_DIR / "scores_frequence.png", dpi=150, bbox_inches="tight")
plt.close()

# Ici, le découpage est beaucoup moins équilibré : près de 90 % des clients ont
# un score de 0, et le score 3 ne contient que quatre clients. C'est une
# conséquence directe de l'asymétrie vue à l'étape 3. Le K-means minimise des
# distances au carré : quelques valeurs très élevées suffisent à former leurs
# propres classes, tandis que la grande majorité des clients est regroupée dans
# une seule. Un client avec une ligne d'achat et un autre avec 189 lignes
# obtiennent ainsi le même score.
#
# ## Score de montant

# Classes de montant, puis conversion en score (tri croissant)
df_user["RevenueCluster"] = kmeans.fit_predict(df_user[["Revenue"]])
df_user = order_cluster("RevenueCluster", "Revenue", df_user, ascending=True)

print(df_user.groupby("RevenueScore")["Revenue"].describe())

ax = df_user["RevenueScore"].value_counts().sort_index().plot.bar()
ax.set_title("Nombre de clients par score de montant")
ax.set_xlabel("Score de montant")
ax.set_ylabel("Nombre de clients")
plt.savefig(FIGURES_DIR / "scores_montant.png", dpi=150, bbox_inches="tight")
plt.close()

# Le phénomène est encore plus marqué pour le montant : environ 99 % des
# clients ont un score de 0, et le score 3 ne compte que trois clients, parmi
# lesquels le client 16446, dont le montant est un artefact des annulations
# (voir l'étape 3). En pratique, cette dimension ne distingue qu'une
# quarantaine de très gros clients du reste de la base.
#
# ## Score RFM global

# Somme des trois scores
df_user["OverallRFMScore"] = df_user["RecencyScore"] + df_user["FrequencyScore"] + df_user["RevenueScore"]

print(df_user["OverallRFMScore"].value_counts().sort_index())

ax = df_user["OverallRFMScore"].value_counts().sort_index().plot.bar()
ax.set_title("Nombre de clients par score RFM global")
ax.set_xlabel("Score RFM global")
ax.set_ylabel("Nombre de clients")
plt.savefig(FIGURES_DIR / "score_rfm_global.png", dpi=150, bbox_inches="tight")
plt.close()

# Valeurs moyennes des indicateurs pour chaque score global
print(df_user.groupby("OverallRFMScore")[["Recency", "Frequency", "Revenue"]].mean().round(1))

# Le score global va de 0 à 8 (le maximum théorique de 9 n'est atteint par
# aucun client), avec un pic à 3. Les moyennes évoluent globalement dans le
# sens attendu : plus le score est élevé, plus la récence est faible et plus la
# fréquence et le montant sont élevés. Les quelques irrégularités entre les
# scores 5 et 8 portent sur seulement 45 clients et ne remettent pas en cause
# cette tendance.
#
# Avant d'interpréter ce score comme une mesure de la « valeur » d'un client,
# je vérifie ce qui le fait réellement varier.

# Part des clients dont le score global se résume au score de récence
part_recence_seule = ((df_user["FrequencyScore"] == 0) & (df_user["RevenueScore"] == 0)).mean()
print(f"Clients dont les scores de fréquence et de montant sont nuls : {part_recence_seule * 100:.0f} %")

# Pour 88 % des clients, les scores de fréquence et de montant valent 0 : leur
# score global est donc exactement leur score de récence. Autrement dit, pour
# la grande majorité de la base, le score RFM tel qu'il est construit ici
# mesure surtout depuis combien de temps le client n'est pas revenu. La
# fréquence et le montant n'interviennent que pour départager le haut de la
# distribution.
#
# ## Segments de clients
#
# Je reprends les seuils de l'exercice :
#
# - **valeur faible** : score global de 0 à 2 ;
# - **valeur moyenne** : score de 3 ou 4 ;
# - **valeur élevée** : score de 5 ou plus.
#
# Ces seuils restent arbitraires ; ils ont l'avantage d'être simples à
# expliquer.

# Attribution d'un segment selon le score global
df_user["Segment"] = "Valeur faible"
df_user.loc[df_user["OverallRFMScore"] > 2, "Segment"] = "Valeur moyenne"
df_user.loc[df_user["OverallRFMScore"] > 4, "Segment"] = "Valeur élevée"

ordre_segments = ["Valeur faible", "Valeur moyenne", "Valeur élevée"]

ax = df_user["Segment"].value_counts().reindex(ordre_segments).plot.bar(rot=0)
ax.set_title("Nombre de clients par segment")
ax.set_xlabel("")
ax.set_ylabel("Nombre de clients")
plt.savefig(FIGURES_DIR / "segments_effectifs.png", dpi=150, bbox_inches="tight")
plt.close()

# Taille et profil médian de chaque segment
profil = df_user.groupby("Segment").agg(
    nb_clients=("CustomerID", "count"),
    recence_mediane=("Recency", "median"),
    frequence_mediane=("Frequency", "median"),
    montant_median=("Revenue", "median"),
    montant_total=("Revenue", "sum"),
).reindex(ordre_segments)

profil["part_du_montant_total_pct"] = profil["montant_total"] / profil["montant_total"].sum() * 100
print(profil.round(1))

# Les deux premiers segments sont de taille comparable, autour de 2 100 et 2
# 200 clients, alors que le segment « valeur élevée » n'en compte qu'une
# quarantaine. Compte tenu de ce qui précède, la différence entre valeur faible
# et valeur moyenne tient surtout à la récence : la médiane passe d'environ 150
# jours à 17 jours. Le segment « valeur élevée » se distingue, lui, sur les
# trois dimensions : avec 1 % des clients, il concentre environ 28 % du montant
# total (un chiffre lui-même gonflé par les annulations comptées deux fois).
#
# Je vérifie enfin où se trouvent les deux clients identifiés à l'étape 3 comme
# des artefacts :

print(df_user[df_user["CustomerID"].isin([12346, 16446])])

# Le client 16446 se retrouve dans le segment « valeur élevée » alors qu'il n'a
# réellement dépensé que 2,90. Le client 12346, dont le dernier achat est
# ancien, reste en « valeur faible ». Cela représente une erreur de classement
# parmi les 45 clients du segment le plus étroit, ce qui n'est pas négligeable
# si ce segment devait servir à cibler une action commerciale.
#
# ## Visualisation des segments
#
# Les axes de fréquence et de montant sont en échelle logarithmique ; en
# échelle linéaire, presque tous les points seraient écrasés dans un coin du
# graphique.

def plot_segments(ax, x, y, log_x=False, log_y=False):
    """Nuage de points de deux indicateurs RFM, coloré par segment."""
    for segment in ordre_segments:
        sous_ensemble = df_user[df_user["Segment"] == segment]
        ax.scatter(sous_ensemble[x], sous_ensemble[y], s=10, alpha=0.6, label=segment)
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    ax.set_xlabel(libelles[x])
    ax.set_ylabel(libelles[y])
    ax.legend()


fig, axes = plt.subplots(1, 3, figsize=(18, 5))

plot_segments(axes[0], "Frequency", "Revenue", log_x=True, log_y=True)
axes[0].set_title("Fréquence et montant")

plot_segments(axes[1], "Recency", "Revenue", log_y=True)
axes[1].set_title("Récence et montant")

plot_segments(axes[2], "Recency", "Frequency", log_y=True)
axes[2].set_title("Récence et fréquence")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "segments_rfm.png", dpi=150, bbox_inches="tight")
plt.close()

# Les graphiques confirment la lecture précédente :
#
# - sur les deux graphiques qui font intervenir la récence, les segments «
#   valeur faible » et « valeur moyenne » sont séparés par une frontière
#   presque verticale autour de 50 jours : c'est bien la récence qui les
#   distingue ;
# - sur le graphique fréquence-montant, ces deux segments se superposent
#   largement, alors que le segment « valeur élevée » occupe le coin supérieur
#   droit ;
# - le point isolé à très haut montant et faible fréquence, dans le segment «
#   valeur élevée », correspond au client 16446.
#
# ## Bilan
#
# La segmentation obtenue est simple à lire et sépare correctement les clients
# récents des clients qui ne sont pas revenus depuis longtemps, ainsi qu'un
# petit groupe de très gros clients. Elle a toutefois des limites qu'il faut
# assumer :
#
# - appliqué à des variables très asymétriques, le K-means en une dimension
#   produit des classes très déséquilibrées pour la fréquence et le montant, si
#   bien que le score global repose surtout sur la récence ;
# - additionner les trois scores revient à leur donner le même poids, alors que
#   la fréquence et le montant sont en partie redondants ;
# - le passage en valeur absolue des annulations à l'étape 1 fait entrer au
#   moins un client à tort dans le segment « valeur élevée » ;
# - aucune validation externe n'est possible ici : on ne sait pas si ces
#   segments correspondent à des comportements futurs différents.
#
# Les pistes pour corriger ces points (montants nets des retours,
# transformation logarithmique avant le K-means, scores par quantiles, K-means
# sur les trois variables standardisées) sont détaillées dans le README.
#
# ## Conclusion générale
#
# Cette étude montre que l'historique de transactions permet de distinguer
# des profils de clients selon leur récence, leur fréquence d'achat et leur
# montant dépensé. Sur les données observées, la récence est le facteur qui
# sépare le plus nettement la majorité des clients, tandis qu'un petit groupe
# concentre une part importante des montants enregistrés. La segmentation
# constitue donc une première lecture utile pour décrire la clientèle et
# formuler des hypothèses de fidélisation.
#
# Ces segments ne doivent cependant pas être interprétés comme une mesure
# définitive de la valeur client ni comme une prédiction de ses achats futurs.
# La fréquence compte des lignes plutôt que des commandes, les montants sont
# gonflés par le traitement des annulations et les classes de fréquence et de
# montant sont fortement déséquilibrées. En conséquence, le segment de forte
# valeur doit être vérifié avant tout ciblage commercial. Pour consolider les
# conclusions, il faudrait recalculer les montants nets des retours, mesurer
# la fréquence par facture, comparer avec des méthodes de scoring moins
# sensibles aux valeurs extrêmes et valider les segments sur une période
# ultérieure.

# Export réutilisable de la table finale par client
df_user.to_csv(DATA_DIR / "rfm_segments.csv", index=False)
print(f"Segmentation exportée : {DATA_DIR / 'rfm_segments.csv'}")
