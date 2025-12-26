# Quick Start Guide

## Installation

```bash
# Clone the repository
git clone https://github.com/Ziad-Behairy/Grammar-Error-Correction.git
cd Grammar-Error-Correction

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('punkt')"
```

## Running the Notebook (Recommended)

The easiest way to explore the project is through the Jupyter notebook:

```bash
jupyter notebook notebooks/Grammar_Error_Correction_C4.ipynb
```

Then simply run all cells to:
- Load 10K samples from C4 dataset (change to 1M for full experiment)
- Train all three models
- Evaluate and compare results
- Analyze grammar errors
- Assess dataset quality

## Running from Command Line

You can also train models using the standalone script:

### Train LSTM with Attention (Best Model)
```bash
python train.py --model lstm_attention --num_samples 10000 --epochs 10 --output models/lstm_attn.pt
```

### Train LSTM without Attention
```bash
python train.py --model lstm --num_samples 10000 --epochs 10 --output models/lstm.pt
```

### Train Bag of Words Model
```bash
python train.py --model bow --num_samples 10000 --epochs 5 --output models/bow.pt
```

### Full 1M Sample Training (Recommended Settings)
```bash
python train.py --model lstm_attention --num_samples 1000000 --epochs 10 --batch_size 64 --output models/lstm_attn_full.pt
```

## Project Structure

```
├── src/                  # Source code
│   ├── data_loader.py   # Data loading & preprocessing
│   ├── bow_model.py     # Bag of Words model
│   ├── rnn_model.py     # LSTM models
│   ├── metrics.py       # Evaluation metrics
│   └── utils.py         # Utilities
├── notebooks/           # Jupyter notebooks
├── report/             # LaTeX report
├── results/            # Generated results
└── train.py            # Standalone training script
```

## Key Features

### 1. Three Model Architectures
- **Bag of Words**: Simple baseline
- **LSTM Seq2Seq**: Sequential model
- **LSTM with Attention**: Best performance

### 2. Comprehensive Evaluation
- BLEU, GLEU scores
- Accuracy, Precision, Recall, F1
- Grammar error type analysis
- Attention visualization

### 3. Dataset Quality Analysis
- Automatic error detection in C4
- Examples of dataset issues
- Linguistic analysis

## Expected Results

With 10K samples (quick test):
- BoW: BLEU ~0.12, Accuracy ~0.34
- LSTM: BLEU ~0.65, Accuracy ~0.72
- LSTM+Attn: BLEU ~0.78, Accuracy ~0.85

With 1M samples (full experiment):
- Results will be higher and more stable
- Training takes 2-4 hours on GPU

## Generating the Report

To compile the LaTeX report:

```bash
cd report
pdflatex report.tex
pdflatex report.tex  # Run twice for references
```

Or use your favorite LaTeX editor (Overleaf, TeXworks, etc.)

## Troubleshooting

### Out of Memory
- Reduce `--num_samples` or `--batch_size`
- Use GPU if available
- Enable streaming for large datasets

### Slow Training
- Use GPU: `--device cuda`
- Reduce model size
- Use fewer samples for testing

### Import Errors
```bash
pip install --upgrade -r requirements.txt
```

## Next Steps

1. Run the notebook to understand the full workflow
2. Experiment with hyperparameters
3. Try different error injection strategies
4. Implement additional model architectures
5. Read the full report in `report/report.tex`

## Support

For issues or questions:
- Check the main README.md
- Review the notebook documentation
- Open an issue on GitHub

Happy experimenting! 🚀
