import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms

def get_cifar10_dataloaders(batch_size, num_clients, noniid=False, alpha=0.5):

    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
    ])

    train_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform_train
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform_test
    )

    targets = np.array(train_dataset.targets)
    indices = np.arange(len(train_dataset))

    if not noniid:  
        np.random.shuffle(indices)
        split_indices = np.array_split(indices, num_clients)
    else:
        split_indices = dirichlet_noniid_split(targets, num_clients, alpha)

    client_loaders = []
    for idxs in split_indices:
        subset = Subset(train_dataset, idxs)
        loader = DataLoader(subset, batch_size=batch_size, shuffle=True)
        client_loaders.append(loader)

    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    return client_loaders, test_loader


def dirichlet_noniid_split(targets, num_clients, alpha):
    num_classes = 10
    indices_per_class = [np.where(targets == c)[0] for c in range(num_classes)]

    client_indices = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        class_indices = indices_per_class[c]
        np.random.shuffle(class_indices)

        proportions = np.random.dirichlet(alpha * np.ones(num_clients))
        split_points = (np.cumsum(proportions) * len(class_indices)).astype(int)[:-1]
        splits = np.split(class_indices, split_points)

        for j in range(num_clients):
            client_indices[j].extend(splits[j].tolist())

    return [np.array(sorted(idxs)) for idxs in client_indices]
