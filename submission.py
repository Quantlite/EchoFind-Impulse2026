import os
import torch
import torch.nn.functional as F

from src.model import AudioEncoder
from src.audio_preprocess import audio_to_mel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Load trained encoder ONCE
# -----------------------------
encoder = AudioEncoder().to(DEVICE)
encoder.load_state_dict(
    torch.load("weights/encoder.pth", map_location=DEVICE)
)
encoder.eval()


# -----------------------------
# REQUIRED FUNCTION 1
# -----------------------------
def get_embedding(audio_path):
    """
    Input: path to audio file
    Output: 512-D embedding (torch tensor)
    """
    mel = audio_to_mel(audio_path)
    if mel is None:
        return None

    # add batch dimension
    mel = mel.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        emb = encoder(mel)

    return emb.squeeze(0)  # [512]


# -----------------------------
# REQUIRED FUNCTION 2
# -----------------------------
def predict_track(noisy_audio_path, database):
    """
    noisy_audio_path: path to query audio
    database: dict {track_id: embedding}

    returns: best matching track_id
    """
    query_emb = get_embedding(noisy_audio_path)
    if query_emb is None:
        return None

    best_track = None
    best_score = -1

    for track_id, emb in database.items():
        score = F.cosine_similarity(query_emb, emb, dim=0).item()
        if score > best_score:
            best_score = score
            best_track = track_id

    return best_trackimport
