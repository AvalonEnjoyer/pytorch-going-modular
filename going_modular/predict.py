"""
Run the script with the path to a PIL image file to get the predicted class of
the immage between pizza, steak, and sushi with the prediction probability.
"""
import os
from pathlib import Path
import requests
import argparse
import torch
import torchvision
from torchvision.transforms import v2
import model_builder

# Defaults for the TinyVGG model and location of the saved state_dict() file
DEFAULTS={
    "input_shape":3,
    "output_shape":3,
    "hidden_units":10,
    "model_weights":"models/05_going_modular_cell_mode_tinyvgg_model.pth",
    "classes":["pizza", "steak", "sushi"],
    "default_image":"https://github.com/mrdbourke/pytorch-deep-learning/blob/main/images/04-pizza-dad.jpeg?raw=true"
}
# CLI to run the script
parser = argparse.ArgumentParser(
    description="take path of a file and return the predicted class on the Tiny VGG model",
    epilog="To run the script 'python going_modular/predict.py --image directory'"
)
parser.add_argument("-i","--image",
                    type=str,
                    default=None)
args = parser.parse_args()

# Get the image path from the image flag
if args.image is not None:
  image_path = args.image
else:
  print(f"No image path provided...Defaulting to pizza-dad image at {DEFAULTS.get("default_image")}")
  image_path = Path("default_image.jpeg")
  with open(image_path, "wb") as f:
    print(f"Downloading the default image..")
    request = requests.get(DEFAULTS.get("default_image"))
    f.write(request.content)

# Device agnostic code
if torch.backends.mps.is_available():
  device="mps"
elif torch.cuda.is_available():
  device="cuda"
else:
  device="cpu"
print(device)

# Function to get transformed image tensor from the image path
def get_image_tensor(image_path:str):
  transform = v2.Compose([
      v2.Resize((64,64)),
      v2.ToDtype(torch.float32, scale=True)
  ])
  image = torchvision.io.decode_image(image_path)
  transformed_image = transform(image)
  return transformed_image

image = get_image_tensor(image_path)

# Get the TinyVGG model from `model_builder.py`
model = model_builder.TinyVGG(
    input_shape=DEFAULTS.get("input_shape"),
    output_shape=DEFAULTS.get("output_shape"),
    hidden_units=DEFAULTS.get("hidden_units")
).to(device)

# Load the state_dict()
model.load_state_dict(torch.load(DEFAULTS.get("model_weights")))

# Run the image through the model to get predictions
model.eval()
with torch.inference_mode():
  image = image.to(device)
  print(f"Running prediction on {image.device}")
  logits = model(image.unsqueeze(dim=0)) #Unsqueezing the image to mimic batch
  predictions = torch.softmax(logits, dim=1)
  pred_label = torch.argmax(predictions, dim=1)
  label_name = DEFAULTS.get("classes")[pred_label]
  print(f"Predicted {label_name} with the confidence of {predictions.squeeze()[pred_label.item()].item()*100:.2f}%")
