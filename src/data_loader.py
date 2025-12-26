"""
Data loading and preprocessing for C4 dataset
Handles loading 1M samples and preparing them for GEC tasks
"""

import torch
from datasets import load_dataset
from collections import Counter
import numpy as np
from typing import List, Tuple, Dict
import re


class C4DataLoader:
    """Load and preprocess C4 dataset for Grammar Error Correction"""

    def __init__(self, max_samples=1_000_000, max_seq_length=128):
        """
        Args:
            max_samples: Maximum number of samples to load (default 1M)
            max_seq_length: Maximum sequence length for padding
        """
        self.max_samples = max_samples
        self.max_seq_length = max_seq_length
        self.vocab = None
        self.word2idx = None
        self.idx2word = None

    def load_c4_data(self, split='train', streaming=True):
        """
        Load C4 dataset from HuggingFace

        Args:
            split: Dataset split to load
            streaming: Use streaming to avoid loading entire dataset

        Returns:
            List of text samples
        """
        print(f"Loading C4 dataset (max {self.max_samples:,} samples)...")

        dataset = load_dataset("allenai/c4", "en", split=split, streaming=streaming, trust_remote_code=True)

        samples = []
        for idx, example in enumerate(dataset):
            if idx >= self.max_samples:
                break

            text = example['text'].strip()
            if len(text) > 20 and len(text) < 500:
                samples.append(text)

            if (idx + 1) % 100000 == 0:
                print(f"Loaded {idx + 1:,} samples...")

        print(f"Total samples loaded: {len(samples):,}")
        return samples

    def introduce_errors(self, text: str) -> str:
        """
        Introduce grammatical errors to create training pairs
        Simulates common grammar mistakes

        Args:
            text: Original correct text

        Returns:
            Text with introduced errors
        """
        words = text.split()

        if len(words) < 3:
            return text

        error_type = np.random.choice(['verb', 'article', 'preposition', 'plural', 'none'],
                                      p=[0.25, 0.25, 0.15, 0.15, 0.20])

        if error_type == 'verb':
            # Subject-verb agreement errors
            for i in range(len(words) - 1):
                if words[i].lower() in ['he', 'she', 'it'] and words[i+1] in ['are', 'were']:
                    words[i+1] = 'is' if words[i+1] == 'are' else 'was'
                    break
                elif words[i].lower() in ['they', 'we'] and words[i+1] in ['is', 'was']:
                    words[i+1] = 'are' if words[i+1] == 'is' else 'were'
                    break

        elif error_type == 'article':
            # Article errors (a/an)
            for i in range(len(words) - 1):
                if words[i].lower() == 'a' and words[i+1] and words[i+1][0].lower() in 'aeiou':
                    words[i] = 'an'
                    break
                elif words[i].lower() == 'an' and words[i+1] and words[i+1][0].lower() not in 'aeiou':
                    words[i] = 'a'
                    break

        elif error_type == 'preposition':
            # Wrong preposition
            prep_map = {'in': 'on', 'on': 'in', 'at': 'in', 'to': 'for'}
            for i in range(len(words)):
                if words[i].lower() in prep_map:
                    words[i] = prep_map[words[i].lower()]
                    break

        elif error_type == 'plural':
            # Incorrect pluralization
            for i in range(len(words)):
                if words[i].endswith('s') and len(words[i]) > 3:
                    words[i] = words[i][:-1]
                    break

        return ' '.join(words)

    def create_error_correction_pairs(self, texts: List[str]) -> Tuple[List[str], List[str]]:
        """
        Create pairs of (incorrect, correct) text

        Args:
            texts: List of correct texts

        Returns:
            Tuple of (incorrect_texts, correct_texts)
        """
        print("Creating error-correction pairs...")

        incorrect = []
        correct = []

        for text in texts:
            # Keep some texts unchanged for dataset quality analysis
            if np.random.random() < 0.8:
                incorrect_text = self.introduce_errors(text)
                incorrect.append(incorrect_text)
                correct.append(text)
            else:
                # Some texts remain unchanged
                incorrect.append(text)
                correct.append(text)

        return incorrect, correct

    def build_vocabulary(self, texts: List[str], min_freq=2):
        """
        Build vocabulary from texts

        Args:
            texts: List of texts
            min_freq: Minimum frequency for word to be included
        """
        print("Building vocabulary...")

        word_freq = Counter()
        for text in texts:
            words = text.lower().split()
            word_freq.update(words)

        # Create vocabulary with special tokens
        self.vocab = ['<PAD>', '<UNK>', '<SOS>', '<EOS>']
        self.vocab.extend([word for word, freq in word_freq.items() if freq >= min_freq])

        self.word2idx = {word: idx for idx, word in enumerate(self.vocab)}
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}

        print(f"Vocabulary size: {len(self.vocab):,}")

    def text_to_indices(self, text: str, add_special_tokens=True) -> List[int]:
        """
        Convert text to list of indices

        Args:
            text: Input text
            add_special_tokens: Add SOS/EOS tokens

        Returns:
            List of word indices
        """
        words = text.lower().split()
        indices = []

        if add_special_tokens:
            indices.append(self.word2idx['<SOS>'])

        for word in words:
            indices.append(self.word2idx.get(word, self.word2idx['<UNK>']))

        if add_special_tokens:
            indices.append(self.word2idx['<EOS>'])

        return indices

    def pad_sequences(self, sequences: List[List[int]]) -> np.ndarray:
        """
        Pad sequences to same length

        Args:
            sequences: List of sequences

        Returns:
            Padded numpy array
        """
        max_len = min(max(len(seq) for seq in sequences), self.max_seq_length)

        padded = np.zeros((len(sequences), max_len), dtype=np.int64)

        for i, seq in enumerate(sequences):
            length = min(len(seq), max_len)
            padded[i, :length] = seq[:length]

        return padded
