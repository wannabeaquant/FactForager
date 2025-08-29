import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm
from torch.utils.data import DataLoader

# Import model and tokenizer from local module
from roberta import SHROOMDetector, tokenizer
from data_preprocessing import SHROOMDataset


def train_epoch(model, train_loader, optimizer, device):
    model.train()
    total_loss = 0.0

    for batch in tqdm(train_loader, desc="Training"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        prob_target = batch['prob_target'].to(device)
        binary_target = batch['binary_target'].to(device)

        prob_pred, binary_logits = model(input_ids, attention_mask)

        prob_loss = nn.MSELoss()(prob_pred.squeeze(), prob_target)
        binary_loss = nn.CrossEntropyLoss()(binary_logits, binary_target)
        total_loss_batch = prob_loss + binary_loss

        optimizer.zero_grad()
        total_loss_batch.backward()
        optimizer.step()

        total_loss += total_loss_batch.item()

    return total_loss / len(train_loader)


if __name__ == '__main__':
    # Small example usage (adjust paths and hyperparams for real runs)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SHROOMDetector().to(device)

    # Replace with a real labeled JSON file path
    dataset = SHROOMDataset('train.model-agnostic.json', tokenizer, max_length=256)
    train_loader = DataLoader(dataset, batch_size=8, shuffle=True)

    optimizer = AdamW(model.parameters(), lr=2e-5)

    for epoch in range(3):
        avg_loss = train_epoch(model, train_loader, optimizer, device)
        print(f"Epoch {epoch+1}, Average Loss: {avg_loss:.4f}")
        torch.save(model.state_dict(), f'model_epoch_{epoch+1}.pt')
