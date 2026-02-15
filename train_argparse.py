"""
This can be added to the train.py script from section 5 notebook to run script
from CLI with configurable hyperparameters. Use config.get(key) where the flag
values need to go.
"""
# Setup default directories and hyperparameters
DEFAULTS={
    "train_dir":"data/pizza_steak_sushi/train",
    "test_dir":"data/pizza_steak_sushi/train",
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
                    help="directory of the test data, defaults to 'data/pizza_steak_sushi/train'",
                    default=None)
# Optional flag --learning_rate
parser.add_argument("--learning_rate",
                    type=float,
                    help="training rate of Adam optimizer, defaults to 0.001",
                    default=None)
# Optional flag --batch_size
parser.add_argument("--batch_size",
                    type=int,
                    help="batch size for the dataloader, defaults to 5",
                    default=None)
# Optional flag --num_epochs
parser.add_argument("--num_epochs",
                    type=int,
                    help="number of epochs to train the model for, defaults to 32",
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
