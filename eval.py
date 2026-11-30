import torch

from dataset.tiny_imagenet import get_dataloaders
from models.custom_net import CustomNet

device = 'cuda' if torch.cuda.is_available() else 'cpu'
_, val_loader = get_dataloaders()

model = CustomNet().to(device)
model.load_state_dict(torch.load('checkpoints/model.pth', map_location=device))
model.eval()  # modalità valutazione

correct, total = 0, 0
with torch.no_grad():  # niente gradienti: non stiamo allenando
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        correct += (outputs.argmax(1) == labels).sum().item()  # argmax = classe con punteggio più alto
        total += labels.size(0)

print(f'Validation accuracy: {100 * correct / total:.2f}%')
