from src.training.trainer import federated_training

def contribution_estimation_loo(client_loaders, test_loader,
                                device, num_rounds, local_epochs, lr):

    print("\n=== Computing baseline accuracy (all clients) ===")
    _, baseline_hist = federated_training(
        client_loaders, test_loader, device,
        num_rounds=num_rounds, local_epochs=local_epochs, lr=lr
    )
    baseline_acc = baseline_hist[num_rounds - 1]

    contributions = {}

    for i in range(len(client_loaders)):
        print(f"\n=== Running LOO without client {i} ===")

        reduced_clients = [
            c for j, c in enumerate(client_loaders) if j != i
        ]

        _, hist_wo = federated_training(
            reduced_clients, test_loader, device,
            num_rounds=num_rounds, local_epochs=local_epochs, lr=lr
        )

        acc_wo = hist_wo[num_rounds - 1]
        contributions[i] = baseline_acc - acc_wo

    return contributions
