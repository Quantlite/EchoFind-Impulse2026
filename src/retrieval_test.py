import os
import torch
import torch.nn.functional as F
from audio_preprocess import audio_to_mel
from model import AudioEncoder

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load trained encoder
encoder = AudioEncoder().to(DEVICE)
encoder.load_state_dict(torch.load("weights/encoder.pth", map_location=DEVICE))
encoder.eval()


def get_embedding(path):
    mel = audio_to_mel(path)
    if mel is None:
        return None

   
    mel = mel.unsqueeze(0)   # [1, 1, 128, 216]
    mel = mel.to(DEVICE)

    with torch.no_grad():
        emb = encoder(mel)

    return emb.squeeze(0)


database = {}

root = "data/fma_small"
count = 0

for folder in os.listdir(root):
    folder_path = os.path.join(root, folder)
    if not os.path.isdir(folder_path):
        continue

    for file in os.listdir(folder_path):
        if file.endswith(".mp3"):
            path = os.path.join(folder_path, file)
            emb = get_embedding(path)
            if emb is not None:
                database[path] = emb
                count += 1

        if count >= 50:   # test with 50 songs only
            break
    if count >= 50:
        break

print("Database size:", len(database))


# Pick one song and test retrieval
query_path = list(database.keys())[10]
query_emb = database[query_path]

best_match = None
best_score = -1

for path, emb in database.items():
    score = F.cosine_similarity(query_emb, emb, dim=0).item()
    if score > best_score:
        best_score = score
        best_match = path

print("Query:", query_path)
print("Best Match:", best_match)
print("Similarity Score:", best_score)
