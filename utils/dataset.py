import pandas as pd
import torch
from torch.utils.data import Dataset

class MyDataset(Dataset):

    def __init__(self, file_path):

        df = pd.read_csv(file_path)

        self.x = torch.tensor(
            df["x"].values,
            dtype=torch.float32
        ).view(-1,1)

        self.y = torch.tensor(
            df["y"].values,
            dtype=torch.float32
        ).view(-1,1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]
