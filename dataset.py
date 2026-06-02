# dataset.py

from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision import transforms

from config import (
    data_dir,
    mean,
    std,
    pin_memory
)

# =========================
# Train Transform
# =========================
train_transform = transforms.Compose([

    transforms.RandomHorizontalFlip(),

    transforms.RandomCrop(
        32,
        padding=4
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean,
        std
    )
])

# =========================
# Val/Test Transform
# =========================
val_transform = transforms.Compose([

    transforms.ToTensor(),

    transforms.Normalize(
        mean,
        std
    )
])

# =========================
# Get DataLoader
# =========================
def get_dataloader(
        batch_size,
        num_workers=2
):

    # Train Dataset
    train_dataset = datasets.CIFAR10(

        root=data_dir,

        train=True,

        download=True,

        transform=train_transform
    )

    # Validation Dataset
    val_dataset = datasets.CIFAR10(

        root=data_dir,

        train=False,

        download=True,

        transform=val_transform
    )

    # Train Loader
    train_loader = DataLoader(

        train_dataset,

        batch_size=batch_size,

        shuffle=True,

        num_workers=num_workers,

        pin_memory=pin_memory
    )

    # Validation Loader
    val_loader = DataLoader(

        val_dataset,

        batch_size=batch_size,

        shuffle=False,

        num_workers=num_workers,

        pin_memory=pin_memory
    )

    return train_loader, val_loader