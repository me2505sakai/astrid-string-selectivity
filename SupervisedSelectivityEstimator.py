import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import misc_utils
import pandas as pd


#We choose a simple DL model.
#More complex models could give better results
class SelectivityEstimator(nn.Module):
    def __init__(self, string_helper, configs):
        super().__init__()
        self.embedding_dimension = configs.embedding_dimension
        self.string_helper = string_helper
        self.max_string_length = self.string_helper.max_string_length
        self.alphabet_size = self.string_helper.alphabet_size

        layer_sizes = [128, 64, 32, 16, 8]
        self.model = nn.Sequential(
            nn.Linear(self.embedding_dimension, layer_sizes[0]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[0]),
            nn.Dropout(0.001),
            nn.Linear(layer_sizes[0], layer_sizes[1]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[1]),
            nn.Dropout(0.01),
            nn.Linear(layer_sizes[1], layer_sizes[2]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[2]),
            nn.Dropout(0.01),
            nn.Linear(layer_sizes[2], layer_sizes[3]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[3]),
            nn.Dropout(0.01),
            nn.Linear(layer_sizes[3], layer_sizes[4]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[4]),
            nn.Dropout(0.01),

            nn.Linear(layer_sizes[4], 1),
        )

    def forward(self, x):
        x = torch.sigmoid(self.model(x))
        return x


class SelectivityEstimatorNoSigmoid(nn.Module):
    def __init__(self, string_helper, configs):
        super().__init__()
        self.embedding_dimension = configs.embedding_dimension
        self.string_helper = string_helper
        self.max_string_length = self.string_helper.max_string_length
        self.alphabet_size = self.string_helper.alphabet_size

        layer_sizes = [128, 64, 32, 16, 8]
        self.model = nn.Sequential(
            nn.Linear(self.embedding_dimension, layer_sizes[0]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[0]),
            nn.Dropout(0.001),
            nn.Linear(layer_sizes[0], layer_sizes[1]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[1]),
            nn.Dropout(0.01),
            nn.Linear(layer_sizes[1], layer_sizes[2]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[2]),
            nn.Dropout(0.01),
            nn.Linear(layer_sizes[2], layer_sizes[3]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[3]),
            nn.Dropout(0.01),
            nn.Linear(layer_sizes[3], layer_sizes[4]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[4]),
            nn.Dropout(0.01),

            nn.Linear(layer_sizes[4], 1),
        )

    def forward(self, x):
        x = self.model(x)
        return x


class SelectivityEstimatorNoDropout(nn.Module):
    def __init__(self, string_helper, configs):
        super().__init__()
        self.embedding_dimension = configs.embedding_dimension
        self.string_helper = string_helper
        self.max_string_length = self.string_helper.max_string_length
        self.alphabet_size = self.string_helper.alphabet_size

        layer_sizes = [128, 64, 32, 16, 8]
        self.model = nn.Sequential(
            nn.Linear(self.embedding_dimension, layer_sizes[0]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[0]),
            nn.Linear(layer_sizes[0], layer_sizes[1]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[1]),
            nn.Linear(layer_sizes[1], layer_sizes[2]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[2]),
            nn.Linear(layer_sizes[2], layer_sizes[3]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[3]),
            nn.Linear(layer_sizes[3], layer_sizes[4]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[4]),

            nn.Linear(layer_sizes[4], 1),
        )

    def forward(self, x):
        x = torch.sigmoid(self.model(x))
        return x


class SelectivityEstimatorNoSigmoidNoDropout(nn.Module):
    def __init__(self, string_helper, configs):
        super().__init__()
        self.embedding_dimension = configs.embedding_dimension
        self.string_helper = string_helper
        self.max_string_length = self.string_helper.max_string_length
        self.alphabet_size = self.string_helper.alphabet_size

        layer_sizes = [128, 64, 32, 16, 8]
        self.model = nn.Sequential(
            nn.Linear(self.embedding_dimension, layer_sizes[0]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[0]),
            nn.Linear(layer_sizes[0], layer_sizes[1]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[1]),
            nn.Linear(layer_sizes[1], layer_sizes[2]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[2]),
            nn.Linear(layer_sizes[2], layer_sizes[3]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[3]),
            nn.Linear(layer_sizes[3], layer_sizes[4]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[4]),

            nn.Linear(layer_sizes[4], 1),
        )

    def forward(self, x):
        x = self.model(x)
        return x


class SelectivityEstimatorWide(nn.Module):
    def __init__(self, string_helper, configs):
        super().__init__()
        self.embedding_dimension = configs.embedding_dimension
        self.string_helper = string_helper
        self.max_string_length = self.string_helper.max_string_length
        self.alphabet_size = self.string_helper.alphabet_size

        layer_sizes = [128, 128, 64]
        self.model = nn.Sequential(
            nn.Linear(self.embedding_dimension, layer_sizes[0]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[0]),
            nn.Dropout(0.001),
            nn.Linear(layer_sizes[0], layer_sizes[1]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[1]),
            nn.Dropout(0.01),
            nn.Linear(layer_sizes[1], layer_sizes[2]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[2]),
            nn.Dropout(0.01),

            nn.Linear(layer_sizes[2], 1),
        )

    def forward(self, x):
        x = torch.sigmoid(self.model(x))
        return x


class SelectivityEstimatorWideNoSigmoid(nn.Module):
    def __init__(self, string_helper, configs):
        super().__init__()
        self.embedding_dimension = configs.embedding_dimension
        self.string_helper = string_helper
        self.max_string_length = self.string_helper.max_string_length
        self.alphabet_size = self.string_helper.alphabet_size

        layer_sizes = [128, 128, 64]
        self.model = nn.Sequential(
            nn.Linear(self.embedding_dimension, layer_sizes[0]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[0]),
            nn.Dropout(0.001),
            nn.Linear(layer_sizes[0], layer_sizes[1]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[1]),
            nn.Dropout(0.01),
            nn.Linear(layer_sizes[1], layer_sizes[2]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[2]),
            nn.Dropout(0.01),

            nn.Linear(layer_sizes[2], 1),
        )

    def forward(self, x):
        x = self.model(x)
        return x


class SelectivityEstimatorWideNoDropout(nn.Module):
    def __init__(self, string_helper, configs):
        super().__init__()
        self.embedding_dimension = configs.embedding_dimension
        self.string_helper = string_helper
        self.max_string_length = self.string_helper.max_string_length
        self.alphabet_size = self.string_helper.alphabet_size

        layer_sizes = [128, 128, 64]
        self.model = nn.Sequential(
            nn.Linear(self.embedding_dimension, layer_sizes[0]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[0]),
            nn.Linear(layer_sizes[0], layer_sizes[1]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[1]),
            nn.Linear(layer_sizes[1], layer_sizes[2]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[2]),

            nn.Linear(layer_sizes[2], 1),
        )

    def forward(self, x):
        x = torch.sigmoid(self.model(x))
        return x


class SelectivityEstimatorWideNoSigmoidNoDropout(nn.Module):
    def __init__(self, string_helper, configs):
        super().__init__()
        self.embedding_dimension = configs.embedding_dimension
        self.string_helper = string_helper
        self.max_string_length = self.string_helper.max_string_length
        self.alphabet_size = self.string_helper.alphabet_size

        layer_sizes = [128, 128, 64]
        self.model = nn.Sequential(
            nn.Linear(self.embedding_dimension, layer_sizes[0]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[0]),
            nn.Linear(layer_sizes[0], layer_sizes[1]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[1]),
            nn.Linear(layer_sizes[1], layer_sizes[2]),
            nn.ReLU(),
            nn.BatchNorm1d(layer_sizes[2]),

            nn.Linear(layer_sizes[2], 1),
        )

    def forward(self, x):
        x = self.model(x)
        return x


SELECTIVITY_MODELS = {
    "default": SelectivityEstimator,
    "no_sigmoid": SelectivityEstimatorNoSigmoid,
    "no_dropout": SelectivityEstimatorNoDropout,
    "no_sigmoid_no_dropout": SelectivityEstimatorNoSigmoidNoDropout,
    "wide": SelectivityEstimatorWide,
    "wide_no_sigmoid": SelectivityEstimatorWideNoSigmoid,
    "wide_no_dropout": SelectivityEstimatorWideNoDropout,
    "wide_no_sigmoid_no_dropout": SelectivityEstimatorWideNoSigmoidNoDropout,
}

def build_selectivity_model(string_helper, configs):
    model_type = configs.model_type
    if model_type not in SELECTIVITY_MODELS:
        available = list(SELECTIVITY_MODELS.keys())
        raise ValueError(f"Unknown model_type: '{model_type}'. Available: {available}")

    return SELECTIVITY_MODELS[model_type](string_helper, configs)

def train_selEst_model(configs, dataset_or_loader, string_helper, log_output_file_path, normalizer):
    device = configs.device
    model = build_selectivity_model(string_helper, configs).to(device)
    loss_fn = misc_utils.build_sel_loss_fn(configs.loss_type)
    #Comment this line during experimentation.
    #model = torch.jit.script(model)

    optimizer = optim.Adam(model.parameters(), lr=configs.lr)

    use_gpu_direct = hasattr(dataset_or_loader, "embeddings_gpu")
    if use_gpu_direct:
        all_x = dataset_or_loader.embeddings_gpu.to(device)
        all_y = dataset_or_loader.normalized_selectivities.to(device)
        num_samples = all_x.size(0)
        batch_size = configs.batch_size

    # for logging
    history = []

    for epoch in tqdm(range(configs.num_epochs), desc="Epochs", position=0, leave=False):
        # learning phase
        model.train()
        batch_losses = []

        if use_gpu_direct:
            perm = torch.randperm(num_samples, device=device)
            for start in range(0, num_samples, batch_size):
                idx = perm[start : start + batch_size]
                string_queries = all_x[idx]
                true_selectivities = all_y[idx]

                optimizer.zero_grad(set_to_none=True)
                predicted_selectivities = model(string_queries)
                loss = loss_fn(predicted_selectivities, true_selectivities, normalizer)

                loss.backward()
                optimizer.step()

                batch_losses.append(loss.detach())
        
        else:
            for string_queries, true_selectivities in dataset_or_loader:
                string_queries = string_queries.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                predicted_selectivities = model(string_queries)
                loss = loss_fn(predicted_selectivities, true_selectivities.float().to(device), normalizer)
                loss.backward()
                optimizer.step()
                batch_losses.append(loss.detach())

        epoch_losses_np = torch.stack(batch_losses).cpu().numpy()
        mean_train_loss = float(np.mean(epoch_losses_np))

        print(f"Epoch: {epoch+1}/{configs.num_epochs} - Train Loss: {mean_train_loss:.4f}")
        print("Summary stats of Loss: Percentile: [0.75, 0.9, 0.95, 0.99] ", [np.quantile(epoch_losses_np, q) for q in [0.75, 0.9, 0.95, 0.99]])

        history.append({
            "epoch": epoch + 1,
            "train_loss": mean_train_loss
        })

    log_df = pd.DataFrame(history)
    log_df.to_csv(log_output_file_path, index=False)
    print(f"Training log successfully saved to {log_output_file_path}")

    return model
