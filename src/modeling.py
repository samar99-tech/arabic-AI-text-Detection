import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)

#the five features
COLS = ["f13_hapax", "f35_paragraphs", "f57_count", "f79_burstiness", "f101_diacritics"]

#four features for Naive Bayes
COLS_NB = ["f13_hapax", "f57_count", "f79_burstiness", "f101_diacritics"]


#baseline
def train_naive_bayes(X_train, y_train):
    model = GaussianNB(priors=[0.5, 0.5])
    model.fit(X_train[COLS_NB], y_train)
    return model


#traditional models
def train_random_forest(X_train, y_train, n_estimators=300, max_depth=None):
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                   class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)
    return model


def train_svm(X_train, y_train, C=10):
    model = make_pipeline(StandardScaler(),
                          SVC(kernel="rbf", C=C, class_weight="balanced",
                              probability=True, random_state=42))
    model.fit(X_train, y_train)
    return model


#neural network on AraBERT embeddings
class BertEmbedder:

  def __init__(self, model_name="aubmindlab/bert-base-arabertv02", max_length=256):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        self.max_length = max_length

  def transform(self, texts, batch_size=32):
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = list(texts[i:i + batch_size])
            tokens = self.tokenizer(batch, padding=True, truncation=True,
                                    max_length=self.max_length, return_tensors="pt")
            with torch.no_grad():
                output = self.model(**tokens)
            embeddings.append(output.last_hidden_state[:, 0, :].numpy())
        return np.vstack(embeddings)


def train_neural_network(E_train, y_train):
    model = MLPClassifier(hidden_layer_sizes=(256, 64), early_stopping=True,
                          max_iter=200, random_state=42)
    model.fit(E_train, y_train)
    return model


