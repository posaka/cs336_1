import argparse
import json

from cs336_basics.bpe_tokenizer import train_bpe
from tests.conftest import vocab_size

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_path", type=str)
    parser.add_argument("--vocab_size", type=int)
    parser.add_argument("--output_path", type=str)

    args = parser.parse_args()

    input_path = args.input_path
    vocab_size = args.vocab_size
    special_tokens = ["<|endoftext|>"]
    output_path = args.output_path

    vocab_and_merges = train_bpe(input_path, vocab_size, special_tokens)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(vocab_and_merges, f, ensure_ascii=False, indent=2)