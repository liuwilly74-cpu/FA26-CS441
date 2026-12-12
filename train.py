"""Train a keyword, logistic regression, SVM or DistilBERT detector."""
import argparse
from pathlib import Path
from src.paths import MODEL, ROOT
from src.training import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("keyword", "lr", "svm", "distilbert"), default="distilbert")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--C", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=443)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--checkpoint", default="distilbert/distilbert-base-uncased")
    args = parser.parse_args()
    args.output = args.output or ROOT / "models" / args.model
    if args.output.resolve() == MODEL.resolve():
        parser.error("Choose a separate output directory to preserve the delivered checkpoint")
    train(args)
