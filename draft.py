import time

from tests.adapters import run_train_bpe

start_time = time.time()
run_train_bpe(
        input_path="tests/fixtures/corpus.en",
        vocab_size=500,
        special_tokens=["<|endoftext|>"],
)

end_time = time.time()
print(end_time - start_time)


