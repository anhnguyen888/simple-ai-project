import os
import torch
from torch.utils.data import DataLoader

from models.model import SimpleModel
from utils.dataset import MyDataset

# Ensure output directory exists
os.makedirs("outputs", exist_ok=True)

dataset = MyDataset("data/sample.csv")

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True
)

model = SimpleModel()

criterion = torch.nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

for epoch in range(100):

    total_loss = 0

    for x,y in loader:

        pred = model(x)

        loss = criterion(pred,y)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch+1}: "
        f"{total_loss:.4f}"
    )

torch.save(
    model.state_dict(),
    "outputs/model.pt"
)

print("Training completed")
