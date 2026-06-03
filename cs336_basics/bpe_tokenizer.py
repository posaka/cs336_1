import os
import token
from pydantic import Field
import regex as re


from cs336_basics.pretokenization_example import find_chunk_boundaries


PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""



def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    pre_token_vocab: dict[tuple[bytes, ...], int] = {}  # 词库，同时用于计数

    # Pretokenize
    with open(input_path, "rb") as f:
        num_processes = 4
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

        # The following is a serial implementation, but you can parallelize this
        # by sending each start/end pair to a set of processes.
        
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunk = f.read(end - start).decode("utf-8", errors="ignore")
            sub_chunks = re.split("|".join([re.escape(special_token) for special_token in special_tokens]), chunk)

            # Run pre-tokenization on your chunk and store the counts for each pre-token
            pre_token_string_matches = [match for sub_chunk in sub_chunks for match in re.finditer(PAT, sub_chunk)]
            for pre_token_string_match in pre_token_string_matches:
                pre_token_string = pre_token_string_match.group()
                pre_token = pre_token_string.encode("utf-8")
                pre_token = tuple([pre_token[i:i + 1] for i in range(len(pre_token))])
                pre_token_vocab[pre_token] = pre_token_vocab.get(pre_token, 0) + 1

    # Merge
    pair_count: dict[tuple[bytes, bytes], int] = {}  # 记录当前所有pair频次
    merged_pair: list[tuple[bytes, bytes]] = []  # 每次合并的pair（即统计出频次最多的pair）
    vocab_count = 256 + len(special_tokens)
    while(vocab_count < vocab_size):
        pair_count = {}
        # 遍历统计pair，找最多
        for pre_token, pre_token_count in pre_token_vocab.items():
            for i in range(len(pre_token) - 1):
                pair = (pre_token[i], pre_token[i + 1])
                pair_count[pair] = pair_count.get(pair, 0) + pre_token_count
        pair, _ = max(pair_count.items(), key=lambda x: (x[1], x[0]))  # 取得出现次数最多的pair
        merged_pair.append(pair)
        # 更新pre_token_vocab
        new_pre_token_vocab: dict[tuple[bytes, ...], int] = {}
        for pre_token, pre_token_count in pre_token_vocab.items():
            new_pre_token_list: list[bytes] = []
            i = 0
            while(i < len(pre_token)):
                if i< len(pre_token) - 1 and pair == (pre_token[i], pre_token[i + 1]):
                    new_pre_token_list.append(b"".join(pair))  # 把pair的两个token合并起来
                    i = i + 1
                else:
                    new_pre_token_list.append(pre_token[i])
                i = i + 1
            new_pre_token = tuple(new_pre_token_list)
            new_pre_token_vocab[new_pre_token] = pre_token_count
        pre_token_vocab = new_pre_token_vocab
        vocab_count += 1
    
    byte_256_tokens_list = [bytes([i]) for i in range(256)]
    special_tokens_list = [x.encode("utf-8") for x in special_tokens]
    merged_tokens_list = [b"".join(pair) for pair in merged_pair]
    token_vocab_list = byte_256_tokens_list + special_tokens_list + merged_tokens_list
    token_vocab = {i: token for i, token in enumerate(token_vocab_list)}

    return (token_vocab, merged_pair)