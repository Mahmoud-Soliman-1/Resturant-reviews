# Restaurant Review Sentiment Analysis

A notebook and Streamlit prototype classify restaurant reviews as positive or negative.

## Question
Can review text be used to predict the binary `Liked` label?

## Data
The notebook expects `Updated_Restaurant_Reviews_Manual5000-.csv` with 4,181 rows and 2 columns, but that CSV is not included here. The saved notebook output shows 3,711 complete records after missing-value removal. The source is not cited. A separate proposal PDF describes a different three-class tweet project; the implemented notebook is binary review classification.

## Method
The notebook cleans text, removes English stop words, builds CountVectorizer features, and compares six classifiers. It also contains saved charts and a sample prediction.

## Results
The saved notebook reports 94.40% accuracy for logistic regression on its test set. It also reports 94.29% for SVM, 94.18% for decision tree, 93.97% for Naive Bayes, 93.86% for random forest, and 91.16% for KNN. These outputs cannot be reproduced from this repository because the input CSV is missing.

## Tools
Python, pandas, NLTK, scikit-learn, Streamlit, Jupyter Notebook.

## Files and run instructions
- [Notebook](<Ai2 Project.ipynb>)
- [Streamlit script](sentimentanalysis.py)
- The dataset used by the notebook is not included. The notebook also contains a local Windows file path, so it needs both the dataset and a path update before it can be rerun.

This repository overlaps with the restaurant-review sentiment project in `DEPI-Graducation-Sentiment-Analysis`, which includes a copy of the dataset.
