import librosa
import numpy as np
import torch

# Global config
SAMPLE_RATE = 22050
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
DURATION = 5  # seconds


def load_audio(path):
    try:
        audio, sr = librosa.load(path, sr=SAMPLE_RATE)
    except Exception:
        # Skip corrupted audio files
        return None

    max_len = SAMPLE_RATE * DURATION

    if len(audio) > max_len:
        audio = audio[:max_len]
    else:
        audio = np.pad(audio, (0, max_len - len(audio)))

    return audio


def audio_to_mel(path):
    audio = load_audio(path)

    if audio is None:
        return None

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )

    mel = librosa.power_to_db(mel, ref=np.max)
    mel = (mel - mel.mean()) / (mel.std() + 1e-9)

    mel = torch.tensor(mel).unsqueeze(0).float()
    return mel
