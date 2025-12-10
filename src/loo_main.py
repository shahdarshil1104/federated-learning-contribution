import yaml
from src.data_utils.cifar_loader import get_cifar10_dataloaders
from src.training.trainer import federated_training
from src.utils.device import get_device

"""
THIS SCRIPT RUNS LOO FOR THE BEST HYPERPARAMETER ONLY.
It is designed to be called from run_all.sh after Phase 1.
"""

if __name__ == "__main__":

    # Best hyperparameter identified from Phase 1
    best_config = {
        "name": "D_lower_lr",
        "num_rounds": 3,
        "local_epochs": 1,
        "lr": 0.001,
        "alpha": 0.3,
        "batch_size": 64,
        "num_clients": 5
    }

    print("\n==============================================")
    print(" Running LOO Contribution Estimation")
    print(" Best Hyperparameter Set: D_lower_lr")
    print("==============================================\n")
    print(best_config)

    # Step 1: Device selection
    device = get_device()

    # Step 2: Load Non-IID data for LOO only once
    client_loaders, test_loader = get_cifar10_dataloaders(
        batch_size=best_config["batch_size"],
        num_clients=best_config["num_clients"],
        noniid=True,            # LOO ALWAYS uses Non-IID
        alpha=best_config["alpha"]
    )

    print("\n📌 Data Loaded for LOO:")
    for i, loader in enumerate(client_loaders):
        print(f"Client {i}: {len(loader.dataset)} samples")

    # Step 3: Train baseline using ALL clients
    print("\n🚀 Training Baseline Model (All Clients)...\n")

    baseline_model, baseline_hist = federated_training(
        client_loaders=client_loaders,
        test_loader=test_loader,
        device=device,
        num_rounds=best_config["num_rounds"],
        local_epochs=best_config["local_epochs"],
        lr=best_config["lr"]
    )

    baseline_acc = baseline_hist[max(baseline_hist.keys())]
    print(f"\n✅ Baseline Accuracy = {baseline_acc:.4f}")

    # Step 4: Compute LOO contributions
    loo_scores = {}

    print("\n==============================================")
    print("     Running Leave-One-Out (LOO)")
    print("==============================================\n")

    for leave_out in range(best_config["num_clients"]):

        print(f"\n🔍 Training WITHOUT Client {leave_out} ...")

        remaining_loaders = [
            loader for idx, loader in enumerate(client_loaders)
            if idx != leave_out
        ]

        model_wo, hist_wo = federated_training(
            client_loaders=remaining_loaders,
            test_loader=test_loader,
            device=device,
            num_rounds=best_config["num_rounds"],
            local_epochs=best_config["local_epochs"],
            lr=best_config["lr"]
        )

        acc_wo = hist_wo[max(hist_wo.keys())]
        contribution = baseline_acc - acc_wo

        loo_scores[leave_out] = contribution

        print(f"Client {leave_out}: Acc_without = {acc_wo:.4f}, Contribution = {contribution:.4f}")

    print("\n==============================================")
    print("        FINAL LOO CONTRIBUTION SCORES")
    print("==============================================\n")

    for cid, score in loo_scores.items():
        print(f"  Client {cid}: {score:.4f}")
