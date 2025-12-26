"""
RNN/LSTM models for Grammar Error Correction
Includes models with and without attention mechanism
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class Encoder(nn.Module):
    """LSTM Encoder for sequence encoding"""

    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int,
                 num_layers: int = 2, dropout: float = 0.3):
        """
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Embedding dimension
            hidden_dim: Hidden state dimension
            num_layers: Number of LSTM layers
            dropout: Dropout probability
        """
        super(Encoder, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers,
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Forward pass

        Args:
            x: Input sequences (batch_size, seq_len)

        Returns:
            outputs: LSTM outputs (batch_size, seq_len, hidden_dim)
            hidden: Final hidden state
            cell: Final cell state
        """
        embedded = self.dropout(self.embedding(x))
        outputs, (hidden, cell) = self.lstm(embedded)

        return outputs, hidden, cell


class Decoder(nn.Module):
    """LSTM Decoder for sequence generation"""

    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int,
                 num_layers: int = 2, dropout: float = 0.3):
        """
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Embedding dimension
            hidden_dim: Hidden state dimension
            num_layers: Number of LSTM layers
            dropout: Dropout probability
        """
        super(Decoder, self).__init__()

        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers,
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden, cell):
        """
        Forward pass for single step

        Args:
            x: Input token (batch_size, 1)
            hidden: Hidden state from encoder
            cell: Cell state from encoder

        Returns:
            prediction: Word predictions (batch_size, vocab_size)
            hidden: Updated hidden state
            cell: Updated cell state
        """
        embedded = self.dropout(self.embedding(x))
        output, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        prediction = self.fc(output.squeeze(1))

        return prediction, hidden, cell


class Attention(nn.Module):
    """Attention mechanism for focusing on relevant parts of input"""

    def __init__(self, hidden_dim: int):
        """
        Args:
            hidden_dim: Hidden state dimension
        """
        super(Attention, self).__init__()

        self.attn = nn.Linear(hidden_dim * 2, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, hidden, encoder_outputs):
        """
        Calculate attention weights and context vector

        Args:
            hidden: Current decoder hidden state (num_layers, batch_size, hidden_dim)
            encoder_outputs: All encoder outputs (batch_size, seq_len, hidden_dim)

        Returns:
            context: Context vector (batch_size, hidden_dim)
            attention_weights: Attention weights (batch_size, seq_len)
        """
        batch_size = encoder_outputs.shape[0]
        seq_len = encoder_outputs.shape[1]

        # Use last layer hidden state
        hidden = hidden[-1].unsqueeze(1).repeat(1, seq_len, 1)

        # Calculate attention scores
        energy = torch.tanh(self.attn(torch.cat((hidden, encoder_outputs), dim=2)))
        attention = self.v(energy).squeeze(2)

        # Normalize attention weights
        attention_weights = F.softmax(attention, dim=1)

        # Calculate context vector
        context = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs)
        context = context.squeeze(1)

        return context, attention_weights


class DecoderWithAttention(nn.Module):
    """LSTM Decoder with Attention mechanism"""

    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int,
                 num_layers: int = 2, dropout: float = 0.3):
        """
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Embedding dimension
            hidden_dim: Hidden state dimension
            num_layers: Number of LSTM layers
            dropout: Dropout probability
        """
        super(DecoderWithAttention, self).__init__()

        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.attention = Attention(hidden_dim)
        # Input is embedding + context
        self.lstm = nn.LSTM(embedding_dim + hidden_dim, hidden_dim, num_layers,
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden, cell, encoder_outputs):
        """
        Forward pass with attention

        Args:
            x: Input token (batch_size, 1)
            hidden: Hidden state
            cell: Cell state
            encoder_outputs: All encoder outputs (batch_size, seq_len, hidden_dim)

        Returns:
            prediction: Word predictions (batch_size, vocab_size)
            hidden: Updated hidden state
            cell: Updated cell state
            attention_weights: Attention weights
        """
        embedded = self.dropout(self.embedding(x))

        # Calculate attention context
        context, attention_weights = self.attention(hidden, encoder_outputs)

        # Concatenate embedding and context
        lstm_input = torch.cat((embedded, context.unsqueeze(1)), dim=2)

        output, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))
        prediction = self.fc(output.squeeze(1))

        return prediction, hidden, cell, attention_weights


class Seq2SeqGEC(nn.Module):
    """Sequence-to-Sequence model for GEC without attention"""

    def __init__(self, vocab_size: int, embedding_dim: int = 256,
                 hidden_dim: int = 512, num_layers: int = 2, dropout: float = 0.3):
        """
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Embedding dimension
            hidden_dim: Hidden state dimension
            num_layers: Number of LSTM layers
            dropout: Dropout probability
        """
        super(Seq2SeqGEC, self).__init__()

        self.encoder = Encoder(vocab_size, embedding_dim, hidden_dim, num_layers, dropout)
        self.decoder = Decoder(vocab_size, embedding_dim, hidden_dim, num_layers, dropout)
        self.vocab_size = vocab_size

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        """
        Forward pass

        Args:
            src: Source sequences (batch_size, src_len)
            trg: Target sequences (batch_size, trg_len)
            teacher_forcing_ratio: Probability of using teacher forcing

        Returns:
            outputs: Predictions (batch_size, trg_len, vocab_size)
        """
        batch_size = src.shape[0]
        trg_len = trg.shape[1]

        outputs = torch.zeros(batch_size, trg_len, self.vocab_size).to(src.device)

        # Encode source sequence
        encoder_outputs, hidden, cell = self.encoder(src)

        # First input is <SOS> token
        decoder_input = trg[:, 0].unsqueeze(1)

        for t in range(1, trg_len):
            prediction, hidden, cell = self.decoder(decoder_input, hidden, cell)
            outputs[:, t] = prediction

            # Teacher forcing
            use_teacher_force = torch.rand(1).item() < teacher_forcing_ratio
            top1 = prediction.argmax(1)

            decoder_input = trg[:, t].unsqueeze(1) if use_teacher_force else top1.unsqueeze(1)

        return outputs


class Seq2SeqGECWithAttention(nn.Module):
    """Sequence-to-Sequence model for GEC with attention"""

    def __init__(self, vocab_size: int, embedding_dim: int = 256,
                 hidden_dim: int = 512, num_layers: int = 2, dropout: float = 0.3):
        """
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Embedding dimension
            hidden_dim: Hidden state dimension
            num_layers: Number of LSTM layers
            dropout: Dropout probability
        """
        super(Seq2SeqGECWithAttention, self).__init__()

        self.encoder = Encoder(vocab_size, embedding_dim, hidden_dim, num_layers, dropout)
        self.decoder = DecoderWithAttention(vocab_size, embedding_dim, hidden_dim,
                                           num_layers, dropout)
        self.vocab_size = vocab_size

    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        """
        Forward pass with attention

        Args:
            src: Source sequences (batch_size, src_len)
            trg: Target sequences (batch_size, trg_len)
            teacher_forcing_ratio: Probability of using teacher forcing

        Returns:
            outputs: Predictions (batch_size, trg_len, vocab_size)
            attention_weights: All attention weights
        """
        batch_size = src.shape[0]
        trg_len = trg.shape[1]

        outputs = torch.zeros(batch_size, trg_len, self.vocab_size).to(src.device)
        all_attention_weights = []

        # Encode source sequence
        encoder_outputs, hidden, cell = self.encoder(src)

        # First input is <SOS> token
        decoder_input = trg[:, 0].unsqueeze(1)

        for t in range(1, trg_len):
            prediction, hidden, cell, attention_weights = self.decoder(
                decoder_input, hidden, cell, encoder_outputs
            )
            outputs[:, t] = prediction
            all_attention_weights.append(attention_weights)

            # Teacher forcing
            use_teacher_force = torch.rand(1).item() < teacher_forcing_ratio
            top1 = prediction.argmax(1)

            decoder_input = trg[:, t].unsqueeze(1) if use_teacher_force else top1.unsqueeze(1)

        return outputs, all_attention_weights
