# MNIST Model Training and Experiment Tracking

## Project Overview

This project trains a neural network to classify handwritten digits from the MNIST dataset using PyTorch. Weights & Biases (W&B) is used to track experiments, monitor training and validation metrics, and visualize sample predictions.

The model uses fully connected hidden layers with ReLU activation and dropout. Several experiments were performed to compare different learning rates and hidden-layer sizes.

## Experiments

Three experiments were performed:

| Experiment | Learning Rate | Hidden Layers | Validation Accuracy |
|---|---:|---|---:|
| 1 | 0.01 | [128, 64] | 95.13% |
| 2 | 0.001 | [128, 64] | 97.96% |
| 3 | 0.001 | [256, 128] | 98.13% |

The best-performing experiment used a learning rate of 0.001 and hidden layers of [256, 128], achieving a validation accuracy of 98.13%.

## W&B Tracking

Weights & Biases is used to track:

- Training loss
- Training accuracy
- Validation loss
- Validation accuracy
- Validation precision
- Validation recall
- Learning rate
- Gradient norms
- Sample model predictions

### W&B Report

[MNIST Model Training and Experiment Tracking](https://forge.coreweave.com/wandb/pnmbaker-vylor/mnist-mlops/reports/MNIST-Model-Training-and-Experiment-Tracking--VmlldzoxODM3NDg4NQ)

## Running the Project Locally

Clone the repository:

```bash
git clone https://github.com/pnmbaker/TrAC-MLOps.git
cd TrAC-MLOps
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```bash
.venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Log in to Weights & Biases:

```bash
wandb login
```

Run the training script:

```bash
python train.py
```

The MNIST dataset will be downloaded automatically when the training script is run.

## Model Output

After training finishes, the trained model weights are saved as:

```text
model.pt
```

The model weights can be loaded into the same model architecture using PyTorch.

## Model Deployment

The trained MNIST model is deployed using FastAPI. The API accepts an uploaded image, converts it to grayscale, preprocesses it to match the MNIST format, and returns the predicted digit and confidence score.

### Run the API Locally

Install the dependencies:

```bash
pip install -r requirements.txt

## Project Files

- `train.py` - Contains the model architecture, training loop, validation, and W&B logging.
- `requirements.txt` - Contains the Python dependencies required to run the project.
- `model.pt` - Contains the trained model weights.
- `README.md` - Contains the project overview and instructions for running the project.