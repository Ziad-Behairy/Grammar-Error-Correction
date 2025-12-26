"""
Evaluation metrics for Grammar Error Correction
Includes BLEU, accuracy, and custom GEC metrics
"""

import numpy as np
from collections import Counter
from typing import List
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.gleu_score import sentence_gleu


def download_nltk_data():
    """Download required NLTK data"""
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)


class GECMetrics:
    """Metrics for evaluating Grammar Error Correction models"""

    def __init__(self):
        download_nltk_data()
        self.smoothing = SmoothingFunction()

    def calculate_bleu(self, references: List[List[str]], hypotheses: List[List[str]]) -> float:
        """
        Calculate BLEU score

        Args:
            references: Reference sentences (list of token lists)
            hypotheses: Predicted sentences (list of token lists)

        Returns:
            BLEU score
        """
        scores = []
        for ref, hyp in zip(references, hypotheses):
            if len(hyp) == 0:
                scores.append(0.0)
                continue

            score = sentence_bleu([ref], hyp,
                                smoothing_function=self.smoothing.method1)
            scores.append(score)

        return np.mean(scores)

    def calculate_gleu(self, references: List[List[str]], hypotheses: List[List[str]]) -> float:
        """
        Calculate GLEU score (variant of BLEU for GEC)

        Args:
            references: Reference sentences
            hypotheses: Predicted sentences

        Returns:
            GLEU score
        """
        scores = []
        for ref, hyp in zip(references, hypotheses):
            if len(hyp) == 0:
                scores.append(0.0)
                continue

            score = sentence_gleu([ref], hyp)
            scores.append(score)

        return np.mean(scores)

    def calculate_accuracy(self, references: List[List[str]], hypotheses: List[List[str]]) -> float:
        """
        Calculate word-level accuracy

        Args:
            references: Reference sentences
            hypotheses: Predicted sentences

        Returns:
            Accuracy score
        """
        total_words = 0
        correct_words = 0

        for ref, hyp in zip(references, hypotheses):
            max_len = max(len(ref), len(hyp))
            total_words += max_len

            for i in range(min(len(ref), len(hyp))):
                if ref[i] == hyp[i]:
                    correct_words += 1

        return correct_words / total_words if total_words > 0 else 0.0

    def calculate_precision_recall_f1(self, references: List[List[str]],
                                      hypotheses: List[List[str]]) -> dict:
        """
        Calculate Precision, Recall, and F1 score for corrections

        Args:
            references: Reference sentences
            hypotheses: Predicted sentences

        Returns:
            Dictionary with precision, recall, and F1
        """
        total_predicted = 0
        total_correct = 0
        total_actual = 0

        for ref, hyp in zip(references, hypotheses):
            ref_set = set(ref)
            hyp_set = set(hyp)

            total_predicted += len(hyp_set)
            total_correct += len(ref_set & hyp_set)
            total_actual += len(ref_set)

        precision = total_correct / total_predicted if total_predicted > 0 else 0.0
        recall = total_correct / total_actual if total_actual > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

    def calculate_all_metrics(self, references: List[List[str]],
                             hypotheses: List[List[str]]) -> dict:
        """
        Calculate all metrics

        Args:
            references: Reference sentences
            hypotheses: Predicted sentences

        Returns:
            Dictionary with all metrics
        """
        metrics = {
            'bleu': self.calculate_bleu(references, hypotheses),
            'gleu': self.calculate_gleu(references, hypotheses),
            'accuracy': self.calculate_accuracy(references, hypotheses)
        }

        prf = self.calculate_precision_recall_f1(references, hypotheses)
        metrics.update(prf)

        return metrics


def analyze_error_types(original: str, predicted: str, reference: str) -> dict:
    """
    Analyze types of errors and corrections

    Args:
        original: Original incorrect text
        predicted: Model prediction
        reference: Correct reference text

    Returns:
        Dictionary with error analysis
    """
    orig_words = original.lower().split()
    pred_words = predicted.lower().split()
    ref_words = reference.lower().split()

    analysis = {
        'total_words': len(orig_words),
        'changed_words': 0,
        'correct_corrections': 0,
        'incorrect_corrections': 0,
        'missed_corrections': 0
    }

    # Compare predictions with reference
    max_len = max(len(orig_words), len(pred_words), len(ref_words))

    for i in range(max_len):
        orig_word = orig_words[i] if i < len(orig_words) else '<PAD>'
        pred_word = pred_words[i] if i < len(pred_words) else '<PAD>'
        ref_word = ref_words[i] if i < len(ref_words) else '<PAD>'

        if orig_word != ref_word:
            # There was an error that should be corrected
            if pred_word == ref_word:
                analysis['correct_corrections'] += 1
            else:
                analysis['missed_corrections'] += 1

        if pred_word != orig_word:
            analysis['changed_words'] += 1
            if pred_word != ref_word:
                analysis['incorrect_corrections'] += 1

    return analysis
