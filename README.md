# Modélisation prédictive : acceptation d'un prêt personnel

Projet de **classification supervisée** pour une banque : prédire si un client va accepter une offre de prêt personnel, afin de mieux cibler les campagnes marketing. Le meilleur modèle est exposé via une **API FastAPI**, conteneurisée avec **Docker**.

## Objectifs

- Créer un modèle prédictif.
- Comparer les performances de différents modèles de classification.
- Déployer le modèle sous forme d'API.

## Dataset

**Bank Personal Loan Modelling** (Kaggle, auteur : Sunil Jacob)

- 5 000 clients, 14 colonnes, aucune valeur manquante.
- **Cible : `Personal Loan`** (1 = a accepté le prêt lors de la dernière campagne, 0 = a refusé).
- Classes déséquilibrées : seulement **9,6 %** d'acceptations.

| Variable | Description |
|---|---|
| Age | Âge du client |
| Experience | Années d'expérience professionnelle |
| Income | Revenu annuel (milliers de $) |
| Family | Taille du foyer |
| CCAvg | Dépense mensuelle moyenne par carte de crédit (milliers de $) |
| Education | 1 : Licence, 2 : Master, 3 : Avancé/Professionnel |
| Mortgage | Valeur du crédit immobilier (milliers de $) |
| Securities Account | Compte titres dans la banque |
| CD Account | Certificat de dépôt dans la banque |
| Online | Utilise la banque en ligne |
| CreditCard | Possède une carte de crédit de la banque |

## Méthodologie

1. **Nettoyage** : 52 valeurs négatives dans `Experience` corrigées par leur valeur absolue ; suppression de `ID` et `ZIP Code`.
2. **Découpage** : 80 % entraînement / 20 % test, avec `stratify` pour conserver la proportion d'acceptations.
3. **Déséquilibre des classes** : `class_weight="balanced"` (régression logistique, arbre, random forest) et `scale_pos_weight` (XGBoost).
4. **Modèles comparés** : régression logistique, arbre de décision, random forest, XGBoost.
5. **Métriques** : précision, rappel, F1-score et AUC sur la classe « accepte ». L'accuracy n'est pas utilisée seule, car un modèle qui répondrait toujours « non » obtiendrait déjà environ 90 %.

## Résultats

![Comparaison des modèles](images/comparaison_modeles.png)

| Modèle | Précision | Rappel | F1 | AUC |
|---|---|---|---|---|
| **XGBoost** | 0,912 | 0,969 | 0,939 | 0,999 |
| Random Forest | 0,903 | 0,969 | 0,935 | 0,999 |
| Arbre de décision | 0,660 | 0,990 | 0,792 | 0,991 |
| Régression logistique | 0,478 | 0,927 | 0,631 | 0,965 |

**Modèle retenu : XGBoost.** Sur le jeu de test (1 000 clients), il détecte 93 des 96 clients qui acceptent le prêt (rappel de 96,9 %), avec 9 faux positifs.

![Matrice de confusion et courbe ROC](images/matrice_confusion_roc.png)

**Limites :**
- L'écart entre XGBoost et Random Forest (moins d'un client sur le jeu de test) n'est pas significatif ; une validation croisée permettrait de confirmer le choix.
- Les résultats reposent sur un seul découpage train/test, avec environ 96 clients positifs dans le test.
- Les poids de classes favorisent le rappel au détriment de la précision, un choix cohérent pour une campagne marketing.

## Structure du projet

```
projet-classification/
├── api/
│   ├── main.py              # API FastAPI
│   └── model.joblib         # Modèle entraîné
├── data/
│   └── Bank_Personal_Loan_Modelling.xlsx
├── images/                  # Captures utilisées dans ce README
├── notebooks/
│   └── 01_bank_personal_loan.ipynb
├── Dockerfile
├── requirements.txt
└── README.md
```

## Lancer le projet

### En local

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows (PowerShell)
pip install -r requirements.txt
uvicorn api.main:app --reload
```

Documentation interactive : http://127.0.0.1:8000/docs

### Avec Docker

```bash
docker build -t loan-personal-api .
docker run -p 8000:8000 loan-personal-api
```

Documentation interactive : http://localhost:8000/docs

> Le modèle a été entraîné avec Python 3.14, scikit-learn 1.9.1 et XGBoost 3.4.1. Ces versions sont fixées dans `requirements.txt` pour que `model.joblib` se recharge correctement.

## Utiliser l'API

**`POST /predict`** : reçoit les caractéristiques d'un client et renvoie la probabilité d'acceptation.

Exemple de requête :

```json
{
  "Age": 40, "Experience": 15, "Income": 180, "Family": 2,
  "CCAvg": 5.0, "Education": 3, "Mortgage": 0,
  "Securities_Account": 0, "CD_Account": 1, "Online": 1, "CreditCard": 0
}
```

Exemple de réponse :

```json
{
  "probabilite_acceptation": 0.9998,
  "prediction": 1,
  "decision": "Acceptera le prêt"
}
```

### Exemple 1 : client à haut revenu

![Requête](images/api_requete_client_haut_revenu.png)
![Réponse](images/api_reponse_acceptation.png)

### Exemple 2 : client à faible revenu

![Requête](images/api_requete_client_faible_revenu.png)
![Réponse](images/api_reponse_refus.png)

## Technologies

Python, pandas, scikit-learn, XGBoost, FastAPI, Uvicorn, Docker.
