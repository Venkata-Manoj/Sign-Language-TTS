# Sign-Language-TTS

Text-to-sign-language converter using LSTM neural networks and computer vision.

## Description

This project converts text input into sign language representations using machine learning. It includes:
- `main.py` - Core application logic
- `trainClassifier.py` - Model training pipeline
- `lstm_model.py` - LSTM neural network implementation
- `createDataset.py` - Dataset preparation utilities
- `collectImgs.py` - Image collection for training data

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the main application to convert text to sign language output.

## Model

The trained model (`sign_lstm_torch.pth`) is a PyTorch LSTM classifier for sign language recognition.

## Contributing

Contributions welcome! Please feel free to submit a Pull Request.