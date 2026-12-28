# Project 02 - Home loan approval with Machine Learning

Artificial Intelligence 2026-27 - Computer Systems Engineering - IPCA

## Team - Group E01

| Student | Number |
|---|---|
| Oier Zuñiga | 51240 |
| Matei Panturu | 51235 |
| Aime-Bruce Ishimwe | 51224 |

## Project overview

A housing finance company has to approve or reject home loan applications. We study 614 of its past decisions with classification, clustering and association rules, to see which characteristics are related to the approval of a loan.

## Dataset

The data is the [Loan Prediction Problem Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset) from Kaggle. We only use the training file, with 614 loans and 13 columns. The class is `Loan_Status`, and it is not balanced: 68.7 % of the loans were approved and 31.3 % rejected.

## Notebooks

| Notebook | Content |
|---|---|
| `01_eda.ipynb` | Metadata, data quality and exploratory analysis |
| `02_classify.ipynb` | Decision tree without libraries, evaluation and optimization |
| `03_clusters.ipynb` | K-Means without libraries, best K and cluster analysis |
| `04_assoc_rules.ipynb` | Apriori without libraries, parameter adjustment and rules |

## Main results

The credit history is what matters most. The best decision tree has only one level and uses `Credit_History`, with a test accuracy of 0.810 and a mean F1 of 0.725. It is a modest model, because it only detects 26 of the 64 rejected loans.

The association rules point to the same attribute: a bad credit history gives a rejection with confidence 0.921 and lift 2.946.

K-Means works best with K = 3, although the silhouette (0.463) shows that the groups are not completely separated. They are applicants with one income, with two incomes and with a high income.

## How to run

```
pip install pandas numpy matplotlib jupyter
cd notebooks
jupyter notebook
```

The notebooks are independent, so they can be opened in any order. Run all the cells in each one. The data is loaded from `../data/loan_train.csv`, and we used Python 3.14.