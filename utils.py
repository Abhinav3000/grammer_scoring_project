import os
import joblib
import numpy as np

def save_model(model, path):
    joblib.dump(model, path)

def load_model(path):
    return joblib.load(path)

def ensure_dir(path):
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d)