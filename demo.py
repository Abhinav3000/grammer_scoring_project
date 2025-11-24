"""demo.py
Small CLI to demo scoring a single audio file.
"""
import argparse
from engine import score_audio

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--audio', required=True, help='path to audio file')
    parser.add_argument('--model', default='model.pkl', help='trained model path')
    args = parser.parse_args()
    score, text = score_audio(args.audio, model_path=args.model)
    print('Transcript:')
    print(text)
    print('\nPredicted grammar score (0-100):', round(score,2))