"""engine.py
High-level function to produce a grammar score from an audio file.
Usage:
from engine import score_audio
score = score_audio('path/to.wav', model_path='model.pkl')
"""
from stt import transcribe
from grammar_features import extract_features_from_text
import joblib
import numpy as np

def load_model(model_path):
    payload = joblib.load(model_path)
    return payload['model'], payload['keys']

def score_audio(audio_path, model_path='model.pkl', stt_model_size='small'):
    text = transcribe(audio_path, model_size=stt_model_size)
    feats, keys = extract_features_from_text(text)
    model, _ = load_model(model_path)
    score = model.predict([feats])[0]
    # clip to 0-100
    score = float(max(0.0, min(100.0, score)))
    return score, text