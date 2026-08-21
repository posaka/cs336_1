import argparse
import numpy as np
import pickle
from pathlib import Path
import time

from cs336_basics.bpe_tokenizer import Tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab_filepath", type=str)
    parser.add_argument("--merges_filepath", type=str)
    parser.add_argument("--text_filepath", type=str)
    parser.add_argument("--output_dir", type=str)
    args = parser.parse_args()
    vocab_filepath = args.vocab_filepath
    merges_filepath = args.merges_filepath
    text_filepath = args.text_filepath
    output_dir = args.output_dir


    tokenizer = Tokenizer.from_files(
    vocab_filepath=vocab_filepath,
    merges_filepath=merges_filepath,
    special_tokens=["<|endoftext|>"]
    )
    print("composed tokenizer sucessfully")

    start = time.time()
    with open(text_filepath, "r", encoding="utf-8") as f:
        token_ids = tokenizer.encode_iterable(f)
        token_id_array = np.fromiter(token_ids, dtype=np.uint16)
    end = time.time()
    print(f"time to tokenize: {end - start}")

    output_name = Path(text_filepath).stem + "_token_ids.pkl"
    output_path = Path(output_dir) / output_name
    with open(output_path, "wb") as f:
        pickle.dump(token_id_array, f)
    print("tokenized and stored successfully")


if __name__ == "__main__":
    main()

