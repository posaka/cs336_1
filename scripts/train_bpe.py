import argparse
import json
import time
from pathlib import Path

from cs336_basics.bpe_tokenizer import train_bpe

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_path", type=str)
    parser.add_argument("--vocab_size", type=int)
    parser.add_argument("--output_dir", type=str)
    parser.add_argument("--mode", type=str, default="reversible")

    args = parser.parse_args()

    input_path = args.input_path
    vocab_size = args.vocab_size
    special_tokens = ["<|endoftext|>"]
    output_dir = args.output_dir
    mode = args.mode

    start = time.time()
    vocab_and_merges = train_bpe(input_path, vocab_size, special_tokens)
    end = time.time()

    def display_token_for_review(token: bytes) -> str:
        try:
            return token.decode("utf-8")
        except UnicodeDecodeError:
            return rf"\x{token.hex()}"

    display_token = bytes.hex if mode == "reversible" else display_token_for_review

    vocab, merges = vocab_and_merges

    vocab_output = {
        token_id: display_token(token)
        for token_id, token in vocab.items()
    }

    merges_output = [
        [display_token(left), display_token(right)]
        for left, right in merges
    ]
    
    filename = Path(input_path).name
    vocab_path = Path(output_dir) / (filename + "_vocab.json")
    merges_path = Path(output_dir) / (filename + "_merges.json")

    
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab_output, f, ensure_ascii=False, indent=2)

    with open(merges_path, "w", encoding="utf-8") as f:
        json.dump(merges_output, f, ensure_ascii=False, indent=2)

        

    print(f"time: {end - start}")
    longest_token = max(vocab.values(), key=len)
    print(f"longest token: {longest_token}")

if __name__ == "__main__":
    main()