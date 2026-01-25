import os
from torch.utils.data import Dataset
from audio_preprocess import audio_to_mel
from augmentations import augment


class SSLDataset(Dataset):
    def __init__(self, root_dir):
        self.files = []
        for folder in sorted(os.listdir(root_dir)):
            folder_path = os.path.join(root_dir, folder)
            if os.path.isdir(folder_path):
                for f in os.listdir(folder_path):
                    if f.endswith(".mp3"):
                        self.files.append(os.path.join(folder_path, f))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        # Keep trying until a valid audio file is found
        while True:
            path = self.files[idx]
            mel = audio_to_mel(path)

            if mel is not None:
                view1 = augment(mel)
                view2 = augment(mel)
                return view1, view2

            # Move to next file if corrupted
            idx = (idx + 1) % len(self.files)
