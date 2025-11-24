"""stt.py
Wrapper around Whisper for speech-to-text.
Usage: from stt import transcribe; text = transcribe('path/to/audio.wav')
"""
import os
import subprocess
import whisper
import whisper.audio as wa

# 🔧 Absolute path to ffmpeg binary
FFMPEG_PATH = r"C:\Users\abhin\OneDrive\Desktop\grammar_scoring_project\venv\lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe"

# 💥 Ensure ffmpeg exists
if not os.path.exists(FFMPEG_PATH):
    raise FileNotFoundError(f"ffmpeg binary not found at {FFMPEG_PATH}")

# ✅ Add to PATH properly (no quotes)
os.environ["PATH"] += os.pathsep + os.path.dirname(FFMPEG_PATH)
os.environ["FFMPEG_BINARY"] = FFMPEG_PATH
wa.FFMPEG_PATH = FFMPEG_PATH

# 🧪 Test run
try:
    version_info = subprocess.run(
        [FFMPEG_PATH, "-version"], capture_output=True, text=True, check=True
    ).stdout.splitlines()[0]
    print(f"✅ ffmpeg detected: {version_info}")
except Exception as e:
    print("❌ ffmpeg test failed:", e)

# ⚙️ Patch whisper.audio.load_audio to use absolute ffmpeg path
def load_audio_fixed(audio_path):
    """Force whisper to use absolute ffmpeg binary path."""
    cmd = [
        FFMPEG_PATH,
        "-nostdin",
        "-threads", "1",
        "-i", audio_path,
        "-f", "s16le",
        "-ac", "1",
        "-acodec", "pcm_s16le",
        "-ar", str(16000),
        "-"
    ]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    import numpy as np
    import io
    audio = np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0
    return audio

wa.load_audio = load_audio_fixed  # 💪 Force Whisper to use this safe loader

# Global whisper model cache
_whisper_model = None

def _get_model(size="small"):
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = whisper.load_model(size)
    return _whisper_model

def transcribe(audio_path, model_size="small", language=None):
    """Transcribe audio to text using Whisper."""
    model = _get_model(model_size)
    print(f"🎧 Transcribing: {audio_path}")
    result = model.transcribe(audio_path, language=language, task="transcribe")
    return result.get("text", "").strip()