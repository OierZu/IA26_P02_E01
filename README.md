# Project 02 - Home loan approval with Machine Learning

Artificial Intelligence 2026-27 - Computer Systems Engineering - IPCA

## Team - Group E01

| Student | Number |
|---|---|
| Oier Zuñiga | 51240 |
| Matei Panturu | 51235 |
| Aime-Bruce Ishimwe | 51224 |

## Project overview

We analyse home loan applications with three techniques: classification, clustering and association rules. The objective is to understand which characteristics are related to the approval of a loan.

## Dataset

[Loan Prediction Problem Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset) from Kaggle. We use the training file: 614 loans and 13 columns. The class is `Loan_Status` (68.7 % approved and 31.3 % rejected).

## Notebooks

| Notebook | Content |
|---|---|
| `01_eda.ipynb` | Metadata, data quality and exploratory analysis |
| `02_classify.ipynb` | Decision tree without libraries, evaluation and optimization |
| `03_clusters.ipynb` | K-Means without libraries, best K and cluster analysis |
| `04_assoc_rules.ipynb` | Apriori without libraries, parameter adjustment and rules |

## Main results

* **Classification:** the best tree has only one level and uses `Credit_History`. Test accuracy is 0.810 and mean F1 is 0.725. It detects 26 of the 64 rejected loans.
* **Clustering:** K = 3 (silhouette 0.463). The groups are applicants with one income, with two incomes and with a high income.
* **Association rules:** a bad credit history gives a rejection with confidence 0.921 and lift 2.946.

## How to run

```
pip install pandas numpy matplotlib jupyter
cd notebooks
jupyter notebook
```

Open each notebook and run all the cells. They are independent and load the data from `../data/loan_train.csv`. We used Python 3.14.