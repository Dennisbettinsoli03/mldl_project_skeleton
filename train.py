import torch
import torch.nn as nn
import wandb

from dataset.tiny_imagenet import get_dataloaders
from models.custom_net import CustomNet

EPOCHS = 10

device = 'cuda' if torch.cuda.is_available() else 'cpu'
train_loader, _ = get_dataloaders()
model = CustomNet().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Crea un "run" su wandb (usa la WANDB_API_KEY impostata nel notebook)
wandb.init(project='mldl-lab3', config={'epochs': EPOCHS, 'lr': 1e-3, 'batch_size': 64})

for epoch in range(EPOCHS):
    model.train()
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()              # azzera i gradienti del batch precedente
        outputs = model(inputs)            # forward
        loss = criterion(outputs, labels)  # quanto sbaglia il modello
        loss.backward()                    # calcola i gradienti
        optimizer.step()                   # aggiorna i pesi

        wandb.log({'loss': loss.item(), 'epoch': epoch + 1})  # un punto del grafico per ogni batch

    print(f'Epoch {epoch + 1}/{EPOCHS} - last batch loss: {loss.item():.4f}')

torch.save(model.state_dict(), 'checkpoints/model.pth')
print('Model saved to checkpoints/model.pth')
wandb.finish()
