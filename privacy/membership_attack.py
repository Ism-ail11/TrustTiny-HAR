import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

def run_membership_attack(sketch_in: np.ndarray, sketch_out: np.ndarray):
    X = np.concatenate([sketch_in, sketch_out], axis=0)
    y = np.concatenate([np.ones((len(sketch_in),)), np.zeros((len(sketch_out),))], axis=0)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    clf = LogisticRegression(max_iter=500)
    clf.fit(Xtr, ytr)
    p = clf.predict_proba(Xte)[:,1]
    return {"membership_auroc": float(roc_auc_score(yte, p))}
