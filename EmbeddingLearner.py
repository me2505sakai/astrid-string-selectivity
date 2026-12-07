import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import pandas as pd



#One can use any DL architecture for embedding including fully connected models, GRU, LSTM etc.
#The paper "Convolutional Embedding for Edit Distance" showed CNN-1D models can
#learn some interesting embeddings related to edit distance.
#This model is adapted from that paper.
class EmbeddingCNNNetwork(nn.Module):
    def __init__(self, string_helper, configs):
        super(EmbeddingCNNNetwork, self).__init__()
        self.embedding_dimension = configs.embedding_dimension
        self.string_helper = string_helper
        self.channel_size = configs.channel_size
        self.max_string_length = self.string_helper.max_string_length
        self.alphabet_size = self.string_helper.alphabet_size

        self.conv = nn.Sequential(
            nn.Conv1d(1, self.channel_size, 3, 1, padding=1, bias=False),
            nn.AvgPool1d(2),
            nn.Conv1d(self.channel_size, self.channel_size, 3, 1, padding=1, bias=False),
            nn.AvgPool1d(2),
            nn.Conv1d(self.channel_size, self.channel_size, 3, 1, padding=1, bias=False),
            nn.AvgPool1d(2),
        )

        # Size after pooling
        # 8 = 2*2*2 = one for each Conv1d layers
        self.flat_size = self.max_string_length // 8 * self.alphabet_size  * self.channel_size
        self.fc1 = nn.Linear(self.flat_size, self.embedding_dimension)

    #Perform convoution to compute the embedding
    def forward(self, x):
        N = len(x)
        x = x.view(-1, 1, self.max_string_length)
        x = self.conv(x)
        x = x.view(N, self.flat_size)
        x = self.fc1(x)
        return x


def train_embedding_model(configs, train_loader, string_helper, log_output_file_path):
    device = configs.device
    model = EmbeddingCNNNetwork(string_helper, configs).to(device)
    #Comment this line during experimentation.
    #model = torch.jit.script(model)

    optimizer = optim.Adam(model.parameters(), lr=configs.lr)
    criterion = nn.TripletMarginLoss(margin=configs.margin)    

    # for logging
    history = []

    for epoch in tqdm(range(configs.num_epochs), desc="Epochs"):
        # learning phase
        model.train()

        running_loss = torch.zeros(1, device=device)

        for step, (anchor, positive, negative) in enumerate(
            tqdm(train_loader, desc="Training", leave=False, disable=not configs.log_by_batch)
        ):
            batch_size = anchor.size(0)
            conbined = torch.cat([anchor, positive, negative], dim=0).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            conbined_out = model(conbined)
            anchor_out, positive_out, negative_out = torch.split(conbined_out, batch_size, dim=0)

            loss = criterion(anchor_out, positive_out, negative_out)
            loss.backward()
            optimizer.step()

            running_loss += loss.detach()

        mean_train_loss = (running_loss / len(train_loader)).item()

        print(f"Epoch: {epoch+1}/{configs.num_epochs} - Train Loss: {mean_train_loss:.4f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": mean_train_loss
        })

    log_df = pd.DataFrame(history)
    log_df.to_csv(log_output_file_path, index=False)
    print(f"Training log successfully saved to {log_output_file_path}")

    return model
