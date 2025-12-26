"""
Utility functions for training and evaluation
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict
import re


def set_seed(seed=42):
    """Set random seed for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def count_parameters(model: nn.Module) -> int:
    """
    Count trainable parameters in model

    Args:
        model: PyTorch model

    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_epoch(model, iterator, optimizer, criterion, device, clip=1.0):
    """
    Train model for one epoch

    Args:
        model: Model to train
        iterator: Data iterator
        optimizer: Optimizer
        criterion: Loss function
        device: Device to train on
        clip: Gradient clipping value

    Returns:
        Average loss for epoch
    """
    model.train()
    epoch_loss = 0

    for batch in iterator:
        src, trg = batch
        src, trg = src.to(device), trg.to(device)

        optimizer.zero_grad()

        # Forward pass
        if hasattr(model, 'forward') and 'attention' in model.__class__.__name__.lower():
            output, _ = model(src, trg)
        else:
            output = model(src, trg)

        # Reshape for loss calculation
        output_dim = output.shape[-1]
        output = output[:, 1:].contiguous().view(-1, output_dim)
        trg = trg[:, 1:].contiguous().view(-1)

        # Calculate loss
        loss = criterion(output, trg)
        loss.backward()

        # Clip gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)

        optimizer.step()
        epoch_loss += loss.item()

    return epoch_loss / len(iterator)


def evaluate(model, iterator, criterion, device):
    """
    Evaluate model

    Args:
        model: Model to evaluate
        iterator: Data iterator
        criterion: Loss function
        device: Device to evaluate on

    Returns:
        Average loss
    """
    model.eval()
    epoch_loss = 0

    with torch.no_grad():
        for batch in iterator:
            src, trg = batch
            src, trg = src.to(device), trg.to(device)

            # Forward pass
            if hasattr(model, 'forward') and 'attention' in model.__class__.__name__.lower():
                output, _ = model(src, trg, teacher_forcing_ratio=0)
            else:
                output = model(src, trg, teacher_forcing_ratio=0)

            # Reshape for loss calculation
            output_dim = output.shape[-1]
            output = output[:, 1:].contiguous().view(-1, output_dim)
            trg = trg[:, 1:].contiguous().view(-1)

            loss = criterion(output, trg)
            epoch_loss += loss.item()

    return epoch_loss / len(iterator)


def predict_sequence(model, src, src_vocab, trg_vocab, device, max_len=50):
    """
    Generate prediction for a sequence

    Args:
        model: Trained model
        src: Source sequence
        src_vocab: Source vocabulary
        trg_vocab: Target vocabulary
        device: Device
        max_len: Maximum generation length

    Returns:
        Predicted sequence
    """
    model.eval()

    with torch.no_grad():
        src_tensor = torch.LongTensor(src).unsqueeze(0).to(device)

        # Encode
        if hasattr(model, 'encoder'):
            encoder_outputs, hidden, cell = model.encoder(src_tensor)
        else:
            return []

        # Start with SOS token
        trg_indices = [trg_vocab.get('<SOS>', 2)]

        for _ in range(max_len):
            trg_tensor = torch.LongTensor([trg_indices[-1]]).unsqueeze(0).to(device)

            # Decode step
            if hasattr(model.decoder, 'attention'):
                prediction, hidden, cell, _ = model.decoder(
                    trg_tensor, hidden, cell, encoder_outputs
                )
            else:
                prediction, hidden, cell = model.decoder(trg_tensor, hidden, cell)

            # Get predicted token
            pred_token = prediction.argmax(1).item()

            # Stop if EOS token
            if pred_token == trg_vocab.get('<EOS>', 3):
                break

            trg_indices.append(pred_token)

    return trg_indices[1:]


def indices_to_text(indices: List[int], idx2word: Dict[int, str]) -> str:
    """
    Convert indices back to text

    Args:
        indices: List of word indices
        idx2word: Index to word mapping

    Returns:
        Text string
    """
    words = []
    for idx in indices:
        word = idx2word.get(idx, '<UNK>')
        if word not in ['<PAD>', '<SOS>', '<EOS>', '<UNK>']:
            words.append(word)

    return ' '.join(words)


def plot_training_history(train_losses: List[float], val_losses: List[float],
                          title: str = "Training History"):
    """
    Plot training and validation losses

    Args:
        train_losses: List of training losses
        val_losses: List of validation losses
        title: Plot title
    """
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss', linewidth=2)
    plt.plot(val_losses, label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title(title, fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    return plt.gcf()


def plot_attention(attention_weights, src_words, trg_words, title="Attention Weights"):
    """
    Visualize attention weights

    Args:
        attention_weights: Attention weight matrix
        src_words: Source words
        trg_words: Target words
        title: Plot title
    """
    fig, ax = plt.subplots(figsize=(12, 8))

    # Plot heatmap
    sns.heatmap(attention_weights, xticklabels=src_words, yticklabels=trg_words,
                cmap='YlOrRd', ax=ax, cbar_kws={'label': 'Attention Weight'})

    ax.set_xlabel('Source Words', fontsize=12)
    ax.set_ylabel('Target Words', fontsize=12)
    ax.set_title(title, fontsize=14)
    plt.tight_layout()
    return fig


def analyze_grammar_error(original: str, predicted: str, reference: str) -> dict:
    """
    Analyze specific grammar errors

    Args:
        original: Original incorrect sentence
        predicted: Model prediction
        reference: Correct reference

    Returns:
        Analysis dictionary
    """
    analysis = {
        'original': original,
        'predicted': predicted,
        'reference': reference,
        'error_type': None,
        'rule_explanation': None,
        'correctly_fixed': False
    }

    orig_words = original.split()
    pred_words = predicted.split()
    ref_words = reference.split()

    # Check for common error types
    # Subject-verb agreement
    if any(w in original.lower() for w in ['is', 'are', 'was', 'were']):
        analysis['error_type'] = 'Subject-Verb Agreement'
        analysis['rule_explanation'] = 'Verb must agree with subject in number and person'

    # Article errors
    elif any(w in original.lower() for w in ['a', 'an', 'the']):
        analysis['error_type'] = 'Article Usage'
        analysis['rule_explanation'] = 'Use "a" before consonants, "an" before vowels'

    # Preposition errors
    elif any(w in original.lower() for w in ['in', 'on', 'at', 'to', 'for']):
        analysis['error_type'] = 'Preposition Usage'
        analysis['rule_explanation'] = 'Prepositions must match the context (time, place, direction)'

    # Plural/singular errors
    elif any(w.endswith('s') for w in orig_words):
        analysis['error_type'] = 'Plural/Singular Agreement'
        analysis['rule_explanation'] = 'Nouns must agree with quantifiers and determiners'

    # Check if correctly fixed
    analysis['correctly_fixed'] = (predicted.lower() == reference.lower())

    return analysis
