import torch
import numpy as np
import pandas as pd
import librosa
from pathlib import Path
from torch.utils.data import Dataset
from opensoundscape import MelSpectrogram, Audio
from tqdm import tqdm


class FrogDataset(Dataset):


    def __init__(self, dataframe, transform=None, return_phase=False):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform
        self.return_phase = return_phase
        self.classes = ['zhaoshui', 'xiaotuan', 'nizi', 'noise']

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        audio_file = row['file']
        start_time = row['start_time']
        end_time = row['end_time']

        audio_path = Path(audio_file)
        if not audio_path.is_absolute():
            audio_path = Path(audio_file)

        if not audio_path.exists():
            raise FileNotFoundError(f"{audio_path}")

        try:
            audio_data, sr = librosa.load(str(audio_path), sr=None, offset=start_time, duration=end_time - start_time)
        except Exception:
            audio_data, sr = librosa.load(str(audio_path), sr=None)
            start_sample = int(start_time * sr)
            end_sample = int(end_time * sr)
            audio_data = audio_data[start_sample:end_sample]

        audio = Audio(audio_data, sample_rate=sr)

        mel_spectrogram = MelSpectrogram.from_audio(
            audio,
            window_type='hann',
            window_samples=512,
            overlap_samples=256,
            fft_size=512,
            n_mels=64,
            norm='slaney',
            htk=False,
            dB_scale=True,
            scaling='spectrum'
        )

        mel_image = mel_spectrogram.to_image(
            shape=(224, 224),
            channels=1,
            range=(-100, -20),
            return_type='torch'
        )

        if len(mel_image.shape) == 2:
            mel_image = mel_image.unsqueeze(0)
        elif len(mel_image.shape) == 3 and mel_image.shape[0] != 1:
            mel_image = mel_image[0:1, :, :]

        if self.transform:
            mel_image = self.transform(mel_image)

        label = torch.tensor(row[self.classes].values.astype(float), dtype=torch.float32)


        if self.return_phase:

            stft = librosa.stft(audio_data, n_fft=512, hop_length=256, win_length=512, window='hann')
            phase = np.angle(stft)
            

            phase = torch.from_numpy(phase).float().unsqueeze(0)  # shape: (1, freq_bins, time_frames)
            
            return mel_image, phase, label
        else:
            return mel_image, label


def load_data():
    """Load train, validation and test CSV files and print detailed logs."""
    print(f"{'=' * 60}")
    print("Step 1: Loading data")
    print(f"{'=' * 60}")
    print("Reading CSV files...")

    train_df = pd.read_csv("./data/prepare_data/train_df_1.csv")
    print(f"✓ Train set loaded: {len(train_df)} samples")

    val_df = pd.read_csv("./data/prepare_data/val_df.csv")
    print(f"✓ Validation set loaded: {len(val_df)} samples")

    test_df = pd.read_csv("./data/prepare_data/test_set.csv")
    print(f"✓ Test set loaded: {len(test_df)} samples")

    print("\nData overview:")
    print(f"  Train: {len(train_df)} samples")
    print(f"  Validation: {len(val_df)} samples")
    print(f"  Test: {len(test_df)} samples")
    print(f"  Total: {len(train_df) + len(val_df) + len(test_df)} samples\n")

    return train_df, val_df, test_df


def split_data_to_clients(dataframe, num_clients=5):
    """Shuffle the dataframe and split it among N clients."""
    print(f"{'=' * 60}")
    print(f"Step 3: Splitting data to {num_clients} clients")
    print(f"{'=' * 60}")
    print("Shuffling data...")

    dataframe = dataframe.sample(frac=1, random_state=0).reset_index(drop=True)
    print("✓ Shuffle done\n")

    data_per_client = len(dataframe) // num_clients
    client_datasets = []

    print("Assigning data to each client...")
    for i in tqdm(range(num_clients), desc="Assignment", ncols=100):
        start_idx = i * data_per_client
        end_idx = len(dataframe) if i == num_clients - 1 else (i + 1) * data_per_client
        client_df = dataframe.iloc[start_idx:end_idx].copy()
        client_datasets.append(client_df)

    print("\nClient data assignment:")
    for i, client_df in enumerate(client_datasets):
        pct = len(client_df) / len(dataframe) * 100
        print(f"  Client {i + 1}: {len(client_df)} samples ({pct:.1f}%)")
    print()

    return client_datasets

