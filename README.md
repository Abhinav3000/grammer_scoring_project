# Grammar Scoring Engine from Voice Samples

### Overview

This project is an **AI-driven Grammar Scoring Engine** that evaluates spoken English proficiency from voice samples. It automatically converts speech into text, extracts linguistic features, and predicts a grammar accuracy score using machine learning. The goal is to assist in automated language assessment systems and educational tools.

### ✨ Key Features

* **Speech-to-Text Conversion:** Powered by OpenAI Whisper for high-quality transcription.
* **Feature Extraction:** Custom NLP pipeline to analyze grammatical richness, sentence structure, and fluency.
* **Machine Learning Model:** Random Forest Regressor trained to predict grammar scores based on text features.
* **Automated Scoring:** Generates consistent, unbiased grammar scores for each voice input.

### 🧠 Tech Stack

* **Language:** Python 3.10+
* **Libraries:**

  * `openai-whisper` for speech transcription
  * `pandas`, `numpy`, `scikit-learn` for data handling and ML
  * `joblib` for model persistence
  * `tqdm` for progress tracking
  * `ffmpeg` for audio processing

### ⚙️ Project Workflow

1. **Input:** Raw `.wav` voice samples and corresponding grammar scores in `labels.csv`.
2. **Transcription:** Audio files are transcribed into text using Whisper.
3. **Feature Extraction:** Grammar-based text features are computed.
4. **Training:** A Random Forest model learns from labeled examples.
5. **Output:** Trained model saved as `model.pkl` for evaluation and deployment.

### 📊 Model Performance

* **Mean Absolute Error (MAE):** ~0.51
* **Root Mean Square Error (RMSE):** ~0.64

These results indicate a solid baseline for grammar prediction from voice inputs.

### 💻 Setup & Run

1. **Clone this repository:**

   ```bash
   git clone https://github.com/<your-username>/Grammar-Scoring-Engine.git
   cd Grammar-Scoring-Engine
   ```
2. **Create & activate virtual environment:**

   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```
3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```
4. **Train the model:**

   ```bash
   python train.py --data_dir sample_dataset --out_model model.pkl
   ```
5. **(Optional) Demo usage:**

   ```bash
   python demo.py --audio_path sample_dataset/audio/audio_1.wav
   ```

### 🧩 Files & Structure

```
├── sample_dataset/
│   ├── audio/               # Audio recordings (.wav)
│   └── labels.csv           # Ground truth grammar scores
├── train.py                 # Model training script
├── stt.py                   # Speech-to-text (Whisper integration)
├── grammar_features.py      # Text feature extraction logic
├── engine.py                # Model loading & scoring engine
├── utils.py                 # Utility functions
├── requirements.txt         # Dependencies
└── README.md                # Documentation
```

### 🚀 Future Enhancements

* Add caching for transcriptions to reduce runtime.
* Integrate deep learning models (e.g., BERT) for richer grammar insights.
* Deploy as a web API using FastAPI or Flask.

### 🤝 Author

**Abhinav Sangani**
B.Tech Student | Machine Learning Enthusiast
Passionate about building intelligent systems that bridge technology and communication.

---

*This project was developed as part of the SHL Research Intern assessment — demonstrating end-to-end implementation of an AI-powered Grammar Scoring Engine from Voice Samples.*