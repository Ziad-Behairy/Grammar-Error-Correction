#!/usr/bin/env python3
"""
Standalone training script for Grammar Error Correction models
Can be run from command line without Jupyter
"""

import argparse
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm

sys.path.append('src')

from data_loader import C4DataLoader
from bow_model import BagOfWordsGEC
from rnn_model import Seq2SeqGEC, Seq2SeqGECWithAttention
from metrics import GECMetrics
from utils import set_seed, count_parameters


class GECDataset(Dataset):
    """Dataset for Grammar Error Correction"""

    def __init__(self, src_sequences, trg_sequences, data_loader):
        self.src = data_loader.pad_sequences(src_sequences)
        self.trg = data_loader.pad_sequences(trg_sequences)

    def __len__(self):
        return len(self.src)

    def __getitem__(self, idx):
        return (
            torch.LongTensor(self.src[idx]),
            torch.LongTensor(self.trg[idx])
        )


def main(args):
    """Main training function"""

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    print("\nLoading C4 data...")
    data_loader = C4DataLoader(max_samples=args.num_samples, max_seq_length=args.max_seq_len)
    texts = data_loader.load_c4_data(split='train', streaming=True)

    # Create error-correction pairs
    incorrect_texts, correct_texts = data_loader.create_error_correction_pairs(texts)

    # Build vocabulary
    all_texts = incorrect_texts + correct_texts
    data_loader.build_vocabulary(all_texts, min_freq=2)
    vocab_size = len(data_loader.vocab)

    # Convert to indices
    src_indices = [data_loader.text_to_indices(text) for text in incorrect_texts]
    trg_indices = [data_loader.text_to_indices(text) for text in correct_texts]

    # Split data
    n_samples = len(src_indices)
    n_train = int(0.8 * n_samples)
    n_val = int(0.1 * n_samples)

    train_dataset = GECDataset(src_indices[:n_train], trg_indices[:n_train], data_loader)
    val_dataset = GECDataset(
        src_indices[n_train:n_train+n_val],
        trg_indices[n_train:n_train+n_val],
        data_loader
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

    # Create model
    print(f"\nCreating {args.model} model...")
    if args.model == 'bow':
        model = BagOfWordsGEC(vocab_size, hidden_dim=256, output_dim=vocab_size)
    elif args.model == 'lstm':
        model = Seq2SeqGEC(vocab_size, embedding_dim=256, hidden_dim=512)
    elif args.model == 'lstm_attention':
        model = Seq2SeqGECWithAttention(vocab_size, embedding_dim=256, hidden_dim=512)
    else:
        raise ValueError(f"Unknown model: {args.model}")

    model = model.to(device)
    print(f"Model parameters: {count_parameters(model):,}")

    # Training setup
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    # Training loop
    print(f"\nTraining for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0

        for src, trg in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            src, trg = src.to(device), trg.to(device)
            optimizer.zero_grad()

            if args.model == 'bow':
                # BoW model
                batch_size = src.shape[0]
                bow_features = torch.zeros(batch_size, vocab_size).to(device)
                for i in range(batch_size):
                    for idx in src[i]:
                        if 0 < idx < vocab_size:
                            bow_features[i, idx] += 1

                output = model(bow_features)
                loss = criterion(output, trg[:, 1])
            else:
                # Seq2Seq models
                if 'attention' in args.model:
                    output, _ = model(src, trg)
                else:
                    output = model(src, trg)

                output_dim = output.shape[-1]
                output = output[:, 1:].contiguous().view(-1, output_dim)
                trg = trg[:, 1:].contiguous().view(-1)
                loss = criterion(output, trg)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}")

    # Save model
    if args.output:
        torch.save(model.state_dict(), args.output)
        print(f"\nModel saved to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GEC models")
    parser.add_argument("--model", type=str, default="lstm_attention",
                       choices=['bow', 'lstm', 'lstm_attention'],
                       help="Model architecture")
    parser.add_argument("--num_samples", type=int, default=10000,
                       help="Number of samples to use (default: 10000, use 1000000 for full)")
    parser.add_argument("--max_seq_len", type=int, default=64,
                       help="Maximum sequence length")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Batch size")
    parser.add_argument("--epochs", type=int, default=10,
                       help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=0.001,
                       help="Learning rate")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--output", type=str, default=None,
                       help="Path to save model")

    args = parser.parse_args()
    main(args)
