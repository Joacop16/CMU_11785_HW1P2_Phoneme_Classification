# CMU 11-785 HW1P2: Frame-Level Phoneme Classification

An MLP that labels each frame of a speech recording with one of 40 phonemes, trained on LibriSpeech log-mel spectrograms and evaluated in a Kaggle competition. Built with PyTorch for CMU 11-785: Introduction to Deep Learning (Fall 2026).

**Final result: 86.65% validation accuracy and a 0.86627 Kaggle leaderboard score (rank 199), using a 13.46M-parameter MLP.**

## Task

Given a 32-dimensional log-mel spectrogram frame, predict its phoneme label. A single 25 ms frame carries little information, so each frame is classified together with 30 neighboring frames on each side, giving an input of 61 x 32 = 1,952 values.

| | |
|---|---|
| Data | LibriSpeech `train-clean-100` (26,624 utterances), `dev-clean` (2,545), `test-clean` (2,434) |
| Frames | 33.7M train, 1.8M validation, 1.76M test |
| Input | 32-dim log-mel frames (100 frames per second) |
| Output | 40 phoneme classes (including silence) |
| Metric | Frame-level accuracy |
| Constraints | MLP only (no CNNs, RNNs or attention), at most 20M parameters, no external data |

The dataset is not included in this repository. It is distributed through the course Kaggle competition.

## Approach

### Data pipeline
- Utterances are concatenated into one long sequence and zero-padded with 30 frames at both ends, so frames near the edges still get a full context window.
- Each utterance is normalized per feature (mean and variance over time), which removes channel effects as described in the course write-up on cepstral normalization.
- **SpecAugment-style masking:** frequency masking (up to 8 mel bins) and time masking (up to 4 frames). One random mask is drawn per batch, and applied to 70% of training batches. The other 30% pass through clean to keep training stable.

### Model

A cylinder-shaped MLP with 13,462,056 trainable parameters (limit: 20M):

```
input (1952) -> 2048 -> 2048 -> 2048 -> 512 -> 40
```

Every hidden layer uses LeakyReLU followed by dropout (p = 0.19). Weights use Kaiming-normal initialization, chosen to pair with the LeakyReLU activation, and biases start at zero.

### Training

| | |
|---|---|
| Optimizer | AdamW, learning rate 3.39e-4, weight decay 0.065 |
| Scheduler | ReduceLROnPlateau on validation accuracy (factor 0.5, patience 4) |
| Batch size | 2048 |
| Epochs | 90 on the full training set |
| Loss | Cross-entropy |
| Precision | Mixed precision (fp16 autocast with gradient scaling) |

Architectures and hyperparameters were first screened on a 30% subset of the training utterances for 15 to 30 epochs, and only the promising configurations were trained on the full set.

## Hyperparameter search

A Bayesian sweep in Weights & Biases (50 trials, 5 epochs each) explored:

| Parameter | Search space |
|-----------|--------------|
| Optimizer | SGD, Adam, AdamW |
| Learning rate | 3e-4 to 1e-2 (log-uniform) |
| Batch size | 512, 1024, 2048 |
| Weight decay | 0.01 to 0.1 (log-uniform) |
| Dropout | 0.1 to 0.4 |
| Frequency mask width | 2, 4, 6, 8 |
| Time mask width | 4, 8, 12, 16 |

AdamW outperformed both Adam and SGD in the sweep. The summary of all runs is in [`results/run_summary.xlsx`](results/run_summary.xlsx).

![W&B sweeps](assets/wandb_sweeps.png)

## Results

| Run | Change | Val accuracy |
|-----|--------|--------------|
| Run 0 | Baseline architecture (same layer sizes as the final model) | [TODO] |
| Runs 5 and 6 | LeakyReLU compared with the baseline activation | [TODO] |
| Run 7 | Masking with frequency width 4 and time width 8 | ~79% |
| Run 8 | Masking with frequency width 8 and time width 4, full training set | ~86% |
| **Run 9 (final)** | Dropout 0.19, Kaiming init, tuned optimizer settings, 90 epochs | **86.65%** (val loss 0.396) |

Kaggle leaderboard score for the final model: **0.86627**, rank 199.

## What I learned

- Moving from narrow masking in time to wider masking in frequency, together with training on the full dataset, gave the largest single improvement (about 79% to 86% validation accuracy).
- Paired choices matter: Kaiming initialization assumes a ReLU-family activation, and LeakyReLU avoided the dead units seen with the baseline.
- Screening on a data subset and sweeping for only a few epochs makes the search affordable before committing to a long full-data run.

## Repository structure

```
.
├── hw1p2_phoneme_classification.ipynb   # data loading, model, training, inference
├── results/
│   └── run_summary.xlsx                 # summary of experiments
├── assets/
│   └── wandb_sweeps.png                 # hyperparameter sweep results
├── LICENSE
└── README.md
```

## Reproducing

1. Join the course Kaggle competition and download the data (log-mel `.npy` files and transcripts).
2. Open the notebook and set your Kaggle and Weights & Biases credentials through environment variables or the hidden prompts.
3. Run all cells. The final cells write `submission.csv` in the Kaggle format (`ID,TARGET`).

To only inspect the final model without retraining, set `Professor_view = True` in the first cell. This skips training and logging, and loads the trained checkpoint ([download](https://drive.google.com/file/d/1TBPVt6NSzbCLg4DX4oFQzVJza4xcP3D0/view?usp=sharing)).

Requirements: Python 3, PyTorch, torchaudio, NumPy, pandas, scikit-learn, `wandb`, `kaggle`.

## License

GPL-3.0. See [LICENSE](LICENSE).