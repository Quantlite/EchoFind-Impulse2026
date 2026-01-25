import torch
import random

def time_mask(mel, max_width=30):
    mel = mel.clone()
    _, _, T = mel.shape
    t = random.randint(0, max_width)
    t0 = random.randint(0, max(0, T - t))
    mel[:, :, t0:t0+t] = 0
    return mel

def freq_mask(mel, max_width=20):
    mel = mel.clone()
    _, F, _ = mel.shape
    f = random.randint(0, max_width)
    f0 = random.randint(0, max(0, F - f))
    mel[:, f0:f0+f, :] = 0
    return mel

def add_noise(mel, noise_level=0.02):
    noise = torch.randn_like(mel) * noise_level
    return mel + noise


def augment(mel):
    if random.random() < 0.5:
        mel = time_mask(mel)
    if random.random() < 0.5:
        mel = freq_mask(mel)
    if random.random() < 0.5:
        mel = add_noise(mel)
    return mel
