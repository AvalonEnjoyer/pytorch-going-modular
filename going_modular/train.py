"""
Trains a PyTorch image classification model using device-agnostic code.
"""
import os
import torch
from torch import nn
from torchvision.transforms import v2
from timeit import default_timer as timer
import argparse

import data_setup, engine, model_builder, utils


# Setup default directories and hyperparameters
DEFAULTS={
    "train_dir":"data/pizza_steak_sushi/train",
    "test_dir":"data/pizza_steak_sushi/test",
    "num_epochs":5,
    "batch_size":32,
    "hidden_units":10,
    "learning_rate":0.001,
    "color_channels":3,
}

# Create CLI to run `train.py` through terminal
import argparse
parser = argparse.ArgumentParser(description="Train TinyVGG model",
                                 epilog="TinyVGG model will be trained for a given value of trainining/testing dir, learning rate, batch size, number of epochs, and number of hidden_units")

# Optional flag --train_dir
parser.add_argument("--train_dir",
                    type=str,
                    help="directory of the training data, defaults to 'data/pizza_steak_sushi/train'",
                    default=None)
# Optional flag --test_dir
parser.add_argument("--test_dir",
                    type=str,
                    help="directory of the test data, defaults to 'data/pizza_steak_sushi/test'",
                    default=None)
# Optional flag --learning_rate
parser.add_argument("--learning_rate",
                    type=float,
                    help="training rate of Adam optimizer, defaults to 0.001",
                    default=None)
# Optional flag --batch_size
parser.add_argument("--batch_size",
                    type=int,
                    help="batch size for the dataloader, defaults to 32",
                    default=None)
# Optional flag --num_epochs
parser.add_argument("--num_epochs",
                    type=int,
                    help="number of epochs to train the model for, defaults to 5",
                    default=None)
# Optional flag --hidden_units
parser.add_argument("--hidden_units",
                    type=int,
                    help="number of hidden units in each layer of the TinyVGG model, defaults to 10",
                    default=None)
# Optional flag --color_channels
parser.add_argument("--color_channels",
                    type=int,
                    help="number of color channels in image data, defauls to 3",
                    default=None)

# Get the flag values and convert namespace into dictionary with vars()
args = vars(parser.parse_args())

# Dictionary to set the values of parameters to args if not None, else use default values
config={
    key:args.get(key) if args.get(key) is not None else default for key, default in DEFAULTS.items()
}
print(config)

# Setup device agnostic code
if torch.backends.mps.is_available():
  device="mps"
elif torch.cuda.is_available():
  device="cuda"
else:
  device="cpu"

# Create transforms
default_transform = v2.Compose([
  v2.ToImage(),
  v2.Resize((64, 64)),
  v2.ToDtype(torch.float32, scale=True)
  ])

# Create DataLoaders and get class_names
train_dataloader, test_dataloader, class_names = data_setup.create_dataloaders(
    train_dir=config.get("train_dir"),
    test_dir=config.get("test_dir"),
    batch_size=config.get("batch_size"),
    transform=default_transform)

# Create the model
model = model_builder.TinyVGG(
    input_shape=config.get("color_channels"), # number of color channels (3 for RGB)
    hidden_units=config.get("hidden_units"),
    output_shape=len(class_names)
    ).to(device)

# Setup loss function and optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    params=model.parameters(),
    lr=config.get("learning_rate"))

# Start the timer
start_time = timer()
# Start training with help from engine.py
model_results = engine.train(
    model=model,
    train_dataloader=train_dataloader,
    test_dataloader=test_dataloader,
    optimizer=optimizer,
    loss_fn=loss_fn,
    epochs=config.get("num_epochs"),
    device=device)

# End the timer and print out how long it took
end_time = timer()
print(f"[INFO] Total training time: {end_time-start_time:.3f} seconds")

# Save the model
utils.save_model(
    model=model,
    target_dir="models",
    model_name="05_going_modular_script_mode_tinyvgg_model.pth")
