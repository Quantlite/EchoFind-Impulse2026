import os
import torch
import pandas as pd
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.model import AudioEncoder
from src.audio_preprocess import audio_to_mel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load encoder
encoder = AudioEncoder().to(DEVICE)
encoder.load_state_dict(torch.load("weights/encoder.pth", map_location=DEVICE))
encoder.eval()

# Load metadata (you must download tracks.csv from FMA repo)
tracks = pd.read_csv("fma_metadata/tracks.csv", index_col=0)

X = []
y = []

root = "data/fma_small"

for folder in os.listdir(root):
    folder_path = os.path.join(root, folder)
    if not os.path.isdir(folder_path):
        continue

    for file in os.listdir(folder_path):
        if not file.endswith(".mp3"):
            continue

        track_id = int(file.split(".")[0])
        genre = tracks.loc[track_id, ("track", "genre_top")]

        if pd.isna(genre):
            continue

        mel = audio_to_mel(os.path.join(folder_path, file))
        if mel is None:
            continue

        mel = mel.unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            emb = encoder(mel).cpu().numpy()[0]

        X.append(emb)
        y.append(genre)

# Encode labels
le = LabelEncoder()
y = le.fit_transform(y)
X = np.array(X)

# Use only 10% labels
X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=0.1, random_state=42
)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
f1 = f1_score(y_test, y_pred, average="macro")

print("Linear Probe F1 Score:", f1)
