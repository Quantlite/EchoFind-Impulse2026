# EchoFind: self-supervised audio retrieval (IEEE Impulse 2026)

An audio encoder trained **without labels** on the FMA-Small music dataset, used to find which song a short, noisy clip comes from (Shazam-style matching). Built for IEEE Impulse 2026, Signal Processing & Deep Learning track.

## How it works

1. **Pre-processing** (`src/audio_preprocess.py`): load audio at 22,050 Hz, cut or pad to 5 s, compute a 128-band log-mel spectrogram (n_fft 2048, hop 512) and normalise it.
2. **Augmentation** (`src/augmentations.py`): random time masking, frequency masking and additive noise create two different views of the same clip.
3. **Encoder** (`src/model.py`): four strided conv layers (32 → 256 channels) with batch norm, global average pooling and a linear layer to a **512-D, L2-normalised embedding**. A small projection head maps it to 128-D for training.
4. **Training objective** (`src/loss.py`): NT-Xent contrastive loss (SimCLR-style): two views of the same clip are pulled together and all other clips in the batch are pushed apart. No genre labels are used.
5. **Retrieval** (`submission.py`): embed the query clip and return the database track with the highest cosine similarity.
6. **Label-efficiency check** (`notebooks/linear_probe.py`): train a logistic-regression genre classifier on the frozen embeddings using only 10% of the labels and report macro-F1.

## Repository layout

| Path | Purpose |
|---|---|
| `src/` | Pre-processing, augmentations, dataset, encoder, loss, and a small retrieval test |
| `submission.py` | Competition entry points: `get_embedding(audio_path)` and `predict_track(noisy_audio_path, database)` |
| `notebooks/linear_probe.py` | Linear-probe evaluation on FMA genre labels |
| `weights/encoder.pth` | Trained encoder weights (2 MB) |

The training script (`train_ssl.py`) and the dataset are not included in this repository.

## Setup

```bash
git clone https://github.com/Quantlite/EchoFind-Impulse2026.git
cd EchoFind-Impulse2026
pip install -r requirements.txt
```

Download **FMA-Small** into `data/fma_small/` (the folders of `.mp3` files) and, for the linear probe, the FMA metadata into `fma_metadata/tracks.csv`. Both come from the [FMA dataset repository](https://github.com/mdeff/fma).

## Run

Run everything from the repository root.

```python
# Retrieval with the competition functions
from submission import get_embedding, predict_track

database = {"track_a": get_embedding("data/fma_small/000/000002.mp3")}
print(predict_track("query_clip.mp3", database))
```

```bash
# Quick retrieval check on the first 50 tracks
PYTHONPATH=src python src/retrieval_test.py

# Linear probe (10% of labels)
PYTHONPATH=. python notebooks/linear_probe.py
```

**Input:** an audio file that librosa can read. Only the first 5 s are used.
**Output:** a 512-D embedding per clip, and the best-matching track ID for a query.

## Results

No retrieval accuracy or linear-probe F1 scores are recorded in this repository yet.

## Known limitations

- `src/retrieval_test.py` queries the database with one of its own tracks, so it checks the plumbing, not robustness to noise.
- Only the first 5 seconds of each track are embedded.
- `predict_track` compares the query against every track in turn; a large database would need a vector index.
