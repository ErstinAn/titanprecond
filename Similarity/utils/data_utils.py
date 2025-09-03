import torch
import torchvision
import torchvision.transforms  as transforms
import os


def load_train_test_loaders(cfg):
    if cfg.dataset.dataset_name == 'cifar-100':
        train_loader, test_loader = load_cifar100(cfg)
    elif cfg.dataset.dataset_name.lower() == 'cifar-10':
        train_loader, test_loader = load_cifar10(cfg)
    elif cfg.dataset.dataset_name.lower() == 'mnist':
        train_loader, test_loader = load_mnist(cfg)
    elif cfg.dataset.dataset_name == 'imagenet':
        pass
    else:
        raise ValueError(f"Unexpected dataset_name: {cfg.dataset.dataset_name}")
    return train_loader, test_loader

def load_cifar100(cfg):
    print('==> Preparing data..')
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.507, 0.487, 0.441], std=[0.267, 0.256, 0.276]),
    ])
    
    # Normalize the test set same as training set without augmentation
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.507, 0.487, 0.441], std=[0.267, 0.256, 0.276]),
    ])

    train_dataset = torchvision.datasets.CIFAR100(root=cfg.dataset.dataset_path, train=True, transform=train_transform, download=True)
    test_dataset = torchvision.datasets.CIFAR100(root=cfg.dataset.dataset_path, train=False, transform=test_transform, download=True)

    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=cfg.train.batch_size, shuffle=cfg.train.randomlized)
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=cfg.train.test_batch_size, shuffle=cfg.train.randomlized)
    return train_loader, test_loader


def load_cifar10(cfg):
    print('==> Preparing data..')
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4), 
        transforms.RandomHorizontalFlip(),  
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
    # CIFAR10 dataset
    train_dataset = torchvision.datasets.CIFAR10(root=cfg.dataset.dataset_path, train=True, transform=train_transform, download=True)
    test_dataset = torchvision.datasets.CIFAR10(root=cfg.dataset.dataset_path, train=False, transform=test_transform, download=True)
    # This is for Autoencoder training: task is reconstructing the input instead of classification
    # Data load
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=cfg.train.batch_size, shuffle=cfg.train.randomlized)
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=cfg.train.test_batch_size, shuffle=cfg.train.randomlized)
    
    return train_loader, test_loader

def load_mnist(cfg):
    print('==> Preparing data..')
    # MNIST dataset
    train_dataset = torchvision.datasets.MNIST(root=cfg.dataset.dataset_path, train=True, transform=transforms.ToTensor(), download=True)
    test_dataset = torchvision.datasets.MNIST(root=cfg.dataset.dataset_path, train=False, transform=transforms.ToTensor(), download=True)
    # This is for Autoencoder training: task is reconstructing the input instead of classification
    # Data load
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=cfg.train.batch_size, shuffle=cfg.train.randomlized)
    test_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=cfg.train.test_batch_size, shuffle=cfg.train.randomlized)
    
    return train_loader, test_loader


