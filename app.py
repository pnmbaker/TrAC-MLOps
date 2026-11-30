from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image, UnidentifiedImageError
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import io

app = FastAPI(title="MNIST Model API")

class LogisticRegression(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LogisticRegression, self).__init__()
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
        x = x.view(x.size(0), -1)
        x = self.model(x)
        return x

# FIXME: Load your trained model here
# Hint: use the same model class as Assignment 1 and load the weights from model.pt
model = LogisticRegression(input_dim=28*28, output_dim=10)
model.load_state_dict(torch.load("model.pt", map_location=torch.device("cpu")))
model.eval()

@app.get("/")
def root():
    return {"message": "MNIST prediction API is running"}

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ["image/png", "image/jpeg"]:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file must be a PNG or JPEG image."
        )

    try:
        image = Image.open(io.BytesIO(await file.read())).convert('L') # Convert to grayscale
    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image."
        )

    # FIXME: Implement preprocessing of the image
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    image_tensor = transform(image).unsqueeze(0)

    # FIXME: Implement model inference
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, prediction = torch.max(probabilities, dim=1)

    # FIXME: Return the prediction in the appropriate format
    return {
        "prediction": int(prediction.item()),
        "confidence": float(confidence.item())
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)