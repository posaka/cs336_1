python scripts/train_bpe.py \
    --input_path data/TinyStoriesV2-GPT4-train.txt \
    --vocab_size 10000 \
    --output_dir output/


python scripts/train_bpe.py \
    --input_path data/owt_valid.txt \
    --vocab_size 32000 \
    --output_dir output/