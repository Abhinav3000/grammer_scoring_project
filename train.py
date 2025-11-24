"""train.py
Simple training script that:
- reads sample_dataset/labels.csv (filename,score)
- uses stt.transcribe to get text (cached)
- extracts features using grammar_features.extract_features_from_text
- trains a RandomForestRegressor
- saves model to model.pkl
"""
import argparse
import os
import pandas as pd
from stt import transcribe
from grammar_features import extract_features_from_text
from sklearn.ensemble import RandomForestRegressor
import numpy as np
import joblib
from tqdm import tqdm

def main(data_dir, out_model):
    labels_path = os.path.join(data_dir, 'labels.csv')
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f'labels.csv not found in {data_dir}')
    df = pd.read_csv(labels_path)
    X = []
    y = []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        audio_path = os.path.join(data_dir, 'audio', row['filename'])

        # 🔍 Debugging info to verify audio path
        print(f"\n🎧 Trying to load: {audio_path}")
        print("Exists?", os.path.exists(audio_path))

        # Handle case where file might need '.wav'
        if not os.path.exists(audio_path) and not audio_path.endswith('.wav'):
            audio_path += '.wav'
            print("🔁 Retrying with:", audio_path)
            print("Exists now?", os.path.exists(audio_path))

        if not os.path.exists(audio_path):
            print('❌ Missing audio:', audio_path)
            continue

        text = transcribe(audio_path)
        feats, keys = extract_features_from_text(text)
        X.append(feats)
        y.append(row['score'])

    X = np.array(X)
    y = np.array(y)

    # simple train-test split
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # validation metrics
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    preds = model.predict(X_val)
    print('MAE:', mean_absolute_error(y_val, preds))
    print('RMSE:', mean_squared_error(y_val, preds) ** 0.5)


    joblib.dump({'model': model, 'keys': keys}, out_model)
    print('✅ Saved model to', out_model)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--out_model', default='model.pkl')
    args = parser.parse_args()
    main(args.data_dir, args.out_model)