python scripts/train_bpe.py \
    --input_path data/TinyStoriesV2-GPT4-train.txt \
    --vocab_size 10000 \
    --output_dir output/


python scripts/train_bpe.py \
    --input_path data/owt_train.txt \
    --vocab_size 32000 \
    --output_dir output/

python scripts/tokenizer_experiments/tokenize_whole_text.py \
    --vocab_filepath output/TinyStoriesV2-GPT4-train_vocab.json \
    --merges_filepath output/TinyStoriesV2-GPT4-train_merges.json \
    --text_filepath data/TinyStoriesV2-GPT4-train.txt \
    --output_dir output/

python scripts/tokenizer_experiments/tokenize_whole_text.py \
    --vocab_filepath output/owt_train.txt_vocab.json \
    --merges_filepath output/owt_train.txt_merges.json \
    --text_filepath data/owt_train.txt \
    --output_dir output/