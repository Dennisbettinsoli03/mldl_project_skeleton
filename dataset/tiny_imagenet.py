import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder


def get_dataloaders(batch_size=64):
    # Define transformations for the dataset
    transform = transforms.ToTensor()

    # Load the dataset (val al posto di test: il test set non ha etichette)
    tiny_imagenet_dataset_train = ImageFolder(root='data/tiny-imagenet-200/train', transform=transform)
    tiny_imagenet_dataset_val = ImageFolder(root='data/tiny-imagenet-200/val', transform=transform)

    # Create a DataLoader (num_workers=2: carica i batch in parallelo, molto più veloce)
    dataloader_train = DataLoader(tiny_imagenet_dataset_train, batch_size=batch_size, shuffle=True, num_workers=2)
    dataloader_val = DataLoader(tiny_imagenet_dataset_val, batch_size=batch_size, shuffle=False, num_workers=2)

    return dataloader_train, dataloader_val
