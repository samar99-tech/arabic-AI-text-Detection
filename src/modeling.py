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
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score)

#the five features
COLS = ["f13_hapax", "f35_paragraphs", "f57_count", "f79_burstiness", "f101_diacritics"]

#four features for Naive Bayes
COLS_NB = ["f13_hapax", "f57_count", "f79_burstiness", "f101_diacritics"]

#baseline five features for Naive Bayes
def train_naive_bayes_5_feature(X_train, y_train):
    model = GaussianNB(priors=[0.5, 0.5])
    model.fit(X_train[COLS], y_train)
    return model
    
#baseline four features for Naive Bayes
def train_naive_bayes_4_feature(X_train, y_train):
    model = GaussianNB(priors=[0.5, 0.5])
    model.fit(X_train[COLS_NB], y_train)
    return model
    
#Naive Bayes with var_smoothing to reduce the effect of zero variance in f35
def train_naive_bayes_smoothing(X_train, y_train, var_smoothing=0.1):
    model = GaussianNB(priors=[0.5, 0.5], var_smoothing=var_smoothing)
    model.fit(X_train[COLS], y_train)
    return model

#validation: compare the three Naive Bayes experiments
def compare_naive_bayes(X_train, y_train, X_val, y_val):
    models = {
        "5 features": (train_naive_bayes_5_feature(X_train, y_train), COLS),
        "5 features + var_smoothing": (train_naive_bayes_smoothing(X_train, y_train), COLS),
        "4 features": (train_naive_bayes_4_feature(X_train, y_train), COLS_NB),
    }
    for name, (model, cols) in models.items():
        f1 = f1_score(y_val, model.predict(X_val[cols]), average="macro")
        print("Naive Bayes", name, "macro F1:", round(f1, 3))    
        
#traditional models
def train_random_forest(X_train, y_train, n_estimators=300, max_depth=None):
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                   class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)
    return model

#validation: tune Random Forest
def tune_random_forest(X_train, y_train, X_val, y_val):
    best_model, best_f1 = None, 0
    for n in [100, 300]:
        for depth in [None, 10, 20]:
            model = train_random_forest(X_train, y_train, n, depth)
            f1 = f1_score(y_val, model.predict(X_val), average="macro")
            print("RF trees:", n, "depth:", depth, "macro F1:", round(f1, 3))
            if f1 > best_f1:
                best_model, best_f1 = model, f1
    return best_model, best_f1
    
def train_svm(X_train, y_train, C=10):
    model = make_pipeline(StandardScaler(),
                          SVC(kernel="rbf", C=C, class_weight="balanced",
                              probability=True, random_state=42))
    model.fit(X_train, y_train)
    return model
    
#validation: tune SVM
def tune_svm(X_train, y_train, X_val, y_val):
    best_model, best_f1 = None, 0
    for c in [0.1, 1, 10]:
        model = train_svm(X_train, y_train, C=c)
        f1 = f1_score(y_val, model.predict(X_val), average="macro")
        print("SVM C:", c, "macro F1:", round(f1, 3))
        if f1 > best_f1:
            best_model, best_f1 = model, f1
    return best_model, best_f1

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
    
#overfitting check: training vs validation macro F1
def check_overfitting(model, X_train, y_train, X_val, y_val):
    f1_train = f1_score(y_train, model.predict(X_train), average="macro")
    f1_val = f1_score(y_val, model.predict(X_val), average="macro")
    print("Train macro F1:", round(f1_train, 3))
    print("Validation macro F1:", round(f1_val, 3))
    print("Gap:", round(f1_train - f1_val, 3))

#evaluation: accuracy, macro precision, macro recall, macro F1 and ROC-AUC
def evaluate_model(name, model, X, y):
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]
    return {
        "Model": name,
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, average="macro"),
        "Recall": recall_score(y, pred, average="macro"),
        "F1": f1_score(y, pred, average="macro"),
        "ROC-AUC": roc_auc_score(y, prob),
    }

def compare_models(models, y):
    results = [evaluate_model(name, model, X, y) for name, (model, X) in models.items()]
    return pd.DataFrame(results).round(3)

#error analysis
def get_errors(test_df, pred):
    df = test_df.copy()
    df["pred"] = pred
    errors = df[df["pred"] != df["label"]]
    print(errors ["source"].value_counts())
    return errors
    
#feature importance from Random Forest
def feature_importance(rf_model, cols=COLS):
    return pd.Series(rf_model.feature_importances_, index=cols).sort_values(ascending=False)

#saving
def save_model(model, path):
    joblib.dump(model, path)

def load_model(path):
    return joblib.load(path)
