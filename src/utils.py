import librosa
import numpy as np

def preprocess_audio(path, sr=16000, n_mels=128, max_len=400):
    """
    Loads audio → resamples → converts to mel → pads/truncates → returns [1, n_mels, time]
    """
    # Load audio
    y, sr = librosa.load(path, sr=sr, mono=True)

    # Mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=1024,
        hop_length=256,
        n_mels=n_mels
    )

    mel = librosa.power_to_db(mel, ref=np.max)
    # Normalize 0–1
    mel = (mel - mel.min()) / (mel.max() - mel.min() + 1e-6)

    # Ensure fixed time dimension
    if mel.shape[1] > max_len:
        mel = mel[:, :max_len]
    else:
        pad = max_len - mel.shape[1]
        mel = np.pad(mel, ((0, 0), (0, pad)), mode='constant')

    # Final shape: [1, 128, 400]
    mel = mel[np.newaxis, :, :]

    return mel
