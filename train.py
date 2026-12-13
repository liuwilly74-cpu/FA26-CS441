"""Train a keyword, logistic regression, SVM, DistilBERT or DistilRoBERTa detector."""
import argparse
from pathlib import Path
from src.paths import MODEL, ROOT
from src.device import add_arguments
from src.training import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("keyword", "lr", "svm", "distilbert", "distilroberta"), default="distilbert")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--C", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=443)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--checkpoint", help="Base checkpoint; defaults to the Hugging Face model for --model")
    parser.add_argument("--external", action="store_const", const=True, default=False,
                        help="Add InjecAgent training data (D2)")
    parser.add_argument("--external-all", dest="external", action="store_const", const="all",
                        help="Add InjecAgent, deepset and NotInject training data (not used in the reported experiments)")
    parser.add_argument("--d5", action="store_true", help="Add anti-shortcut augmented copies (D5)")
    parser.add_argument("--d6", action="store_true", help="Add hard negative documentation paragraphs (D6)")
    add_arguments(parser)
    args = parser.parse_args()
    args.output = args.output or ROOT / "models" / args.model
    if args.output.resolve() == MODEL.resolve():
        parser.error("Choose a separate output directory to preserve the delivered checkpoint")
    train(args)
