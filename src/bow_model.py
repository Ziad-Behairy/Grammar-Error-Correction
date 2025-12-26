"""
Bag of Words model for Grammar Error Correction
Uses simple BoW representation with neural network
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from typing import List, Tuple


class BagOfWordsGEC(nn.Module):
    """
    Bag of Words model for Grammar Error Correction
    Uses BoW encoding with feedforward neural network
    """

    def __init__(self, vocab_size: int, hidden_dim: int = 256, output_dim: int = None):
        """
        Args:
            vocab_size: Size of vocabulary
            hidden_dim: Hidden layer dimension
            output_dim: Output dimension (vocab size for word prediction)
        """
        super(BagOfWordsGEC, self).__init__()

        if output_dim is None:
            output_dim = vocab_size

        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim

        # Multi-layer feedforward network
        self.fc1 = nn.Linear(vocab_size, hidden_dim)
        self.dropout1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.dropout2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(hidden_dim // 2, output_dim)

    def forward(self, x):
        """
        Forward pass

        Args:
            x: BoW representation (batch_size, vocab_size)

        Returns:
            Output logits (batch_size, output_dim)
        """
        # Normalize BoW counts
        x = x.float()
        x = x / (x.sum(dim=1, keepdim=True) + 1e-10)

        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = self.fc3(x)

        return x


class BoWSequenceCorrector:
    """
    Sequence-level corrector using BoW model
    Processes each word position with context
    """

    def __init__(self, vocab_size: int, max_seq_len: int = 128):
        """
        Args:
            vocab_size: Size of vocabulary
            max_seq_len: Maximum sequence length
        """
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.model = BagOfWordsGEC(vocab_size, hidden_dim=256, output_dim=vocab_size)

    def create_bow_features(self, sequences: np.ndarray) -> torch.Tensor:
        """
        Create BoW features from sequences

        Args:
            sequences: Padded sequences (batch_size, seq_len)

        Returns:
            BoW features (batch_size, vocab_size)
        """
        batch_size = sequences.shape[0]
        bow_features = np.zeros((batch_size, self.vocab_size))

        for i in range(batch_size):
            for idx in sequences[i]:
                if idx > 0 and idx < self.vocab_size:
                    bow_features[i, idx] += 1

        return torch.FloatTensor(bow_features)

    def forward(self, sequences: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through model

        Args:
            sequences: Input sequences

        Returns:
            Corrected sequences
        """
        bow_features = self.create_bow_features(sequences.numpy())
        return self.model(bow_features)
