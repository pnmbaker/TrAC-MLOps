import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import wandb
from sklearn.metrics import precision_score, recall_score

class LogisticRegression(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LogisticRegression, self).__init__()
        # FIXME: Implement the model architecture
        # Hint: Consider adding hidden layers and dropout
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        # FIXME: Implement the forward pass
        x = x.view(x.size(0), -1)
        x = self.model(x)
        return x

# Hyperparameters to experiment with
config = {
    "learning_rate": 0.001,
    "epochs": 10,
    "batch_size": 64,
    "hidden_layers": [256, 128], # Example: two hidden layers
    "dropout_rate": 0.2
}

# Initialize wandb
wandb.init(project="mnist-mlops", config=config)
config = wandb.config # use this so values are read as config.batch_size, etc.

# Load and preprocess data
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)

# Initialize model, loss, and optimizer
model = LogisticRegression(input_dim=28*28, output_dim=10)
wandb.watch(model, log="all")
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)

# Visualize sample predictions
def log_predictions(model, data, target, num_samples=10):
    # FIXME: Implement this function to log prediction samples
    model.eval()
    data = data[:num_samples]
    target = target[:num_samples]

    with torch.no_grad():
        output = model(data)
        predictions = output.argmax(dim=1)

    prediction_table = wandb.Table(
        columns=["Image", "True Label", "Predicted Label"]
    )

    for image, true_label, predicted_label in zip(data, target, predictions):
        display_image = image * 0.3081 + 0.1307
        display_image = display_image.clamp(0, 1)

        prediction_table.add_data(
            wandb.Image(display_image),
            int(true_label.item()),
            int(predicted_label.item())
        )

    wandb.log({
        "prediction_samples": prediction_table
    })

# Training loop
for epoch in range(config.epochs):
    model.train()
    total_train_loss = 0.0
    train_correct = 0
    train_total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        # FIXME: Implement the training step
        # Hint: Remember to log the loss with wandb
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()

        grad_norm = 0.0
        for parameter in model.parameters():
            if parameter.grad is not None:
                grad_norm += parameter.grad.norm(2).item() ** 2
        grad_norm = grad_norm ** 0.5

        optimizer.step()

        predictions = output.argmax(dim=1)
        train_correct += predictions.eq(target).sum().item()
        train_total += target.size(0)
        total_train_loss += loss.item()

        current_learning_rate = optimizer.param_groups[0]["lr"]

        wandb.log({
            "batch_loss": loss.item(),
            "learning_rate": current_learning_rate,
            "gradient_norm": grad_norm,
            "epoch": epoch + 1
        })

    average_train_loss = total_train_loss / len(train_loader)
    train_accuracy = train_correct / train_total

    # Validation
    model.eval()
    correct = 0
    total_validation_loss = 0.0
    all_targets = []
    all_predictions = []

    with torch.no_grad():
        # FIXME: Implement the validation step
        # Hint: Remember to log the accuracy with wandb
        for data, target in test_loader:
            output = model(data)
            loss = criterion(output, target)
            total_validation_loss += loss.item()

            predictions = output.argmax(dim=1)
            correct += predictions.eq(target).sum().item()

            all_targets.extend(target.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    average_validation_loss = total_validation_loss / len(test_loader)
    validation_accuracy = correct / len(test_dataset)

    validation_precision = precision_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0
    )

    validation_recall = recall_score(
        all_targets,
        all_predictions,
        average="macro",
        zero_division=0
    )

    wandb.log({
        "epoch": epoch + 1,
        "training_loss": average_train_loss,
        "training_accuracy": train_accuracy,
        "validation_loss": average_validation_loss,
        "validation_accuracy": validation_accuracy,
        "validation_precision": validation_precision,
        "validation_recall": validation_recall
    })

    print(
        f"Epoch {epoch + 1}/{config.epochs}, "
        f"Training Loss: {average_train_loss:.4f}, "
        f"Training Accuracy: {train_accuracy:.4f}, "
        f"Validation Loss: {average_validation_loss:.4f}, "
        f"Validation Accuracy: {validation_accuracy:.4f}, "
        f"Precision: {validation_precision:.4f}, "
        f"Recall: {validation_recall:.4f}"
    )

    sample_data, sample_target = next(iter(test_loader))

    # Call this function at the end of each epoch or at the end of training
    log_predictions(model, sample_data[:10], sample_target[:10])

torch.save(model.state_dict(), "model.pt")
wandb.save("model.pt")
wandb.finish()