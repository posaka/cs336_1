import os
import token
from pydantic import Field
import regex as re
import line_profiler

from collections import defaultdict


from cs336_basics.pretokenization_example import find_chunk_boundaries


PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def pretokenize(
    input_path: str | os.PathLike,
    special_tokens: list[str]
) -> dict[tuple[bytes, ...], int]:
    
    pre_token_vocab: dict[tuple[bytes, ...], int] = {}  # 词库，同时用于计数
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

    return pre_token_vocab

# @line_profiler.profile
def count_pair(
    pre_token_vocab: dict[tuple[bytes, ...], int]
) -> tuple[dict[tuple[bytes, bytes], int], dict[tuple[bytes, bytes], set[tuple[bytes, ...]]]]:
    pair_count: dict[tuple[bytes, bytes], int] = {}  # 记录当前所有pair频次
    pair_inverted_index: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]] = defaultdict(set)  # 倒排索引
    for pre_token, pre_token_count in pre_token_vocab.items():
        for i in range(len(pre_token) - 1):
            pair = (pre_token[i], pre_token[i + 1])
            pair_count[pair] = pair_count.get(pair, 0) + pre_token_count

            pair_inverted_index[pair].add(pre_token)
    return pair_count, dict(pair_inverted_index)

def get_frequent_pair(
    pair_count: dict[tuple[bytes, bytes], int]
) -> tuple[bytes, bytes]:
    pair, _ = max(pair_count.items(), key=lambda x: (x[1], x[0]))
    return pair



def _dict_update_add(a: dict, b: dict):
    for k in b:
        if k in a:
            if (a[k] + b[k]) > 0:
                a[k] = a[k] + b[k]
            else:
                a.pop(k)
        else:
            a[k] = b[k]

def _dict_add(a: dict, b: dict) -> dict:
    return {k: a.get(k, 0) + b.get(k, 0) for k in a | b}

def _dict_sub(a: dict, b: dict) -> dict:
    return {k: a.get(k, 0) - b.get(k, 0) for k in a | b}

def _dict_muli(a: dict, b: int) -> dict:
    return {k: a[k] * b for k in a}

def count_pair_in_single_pre_token(
    pre_token: tuple[bytes, ...]
) -> dict[tuple[bytes, bytes], int]:
    pair_count: dict[tuple[bytes, bytes], int] = {} 
    for i in range(len(pre_token) - 1):
        pair = (pre_token[i], pre_token[i + 1])
        pair_count[pair] = pair_count.get(pair, 0) + 1
    return pair_count

def update(
    pre_token_vocab: dict[tuple[bytes, ...], int],
    merged_pair: tuple[bytes, bytes],
    pair_inverted_index: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]],
    pair_count: dict[tuple[bytes, bytes], int]
) -> None:
    count_diff_accumulator = {}
    for pre_token in pair_inverted_index[merged_pair].copy():
        # 更新 pre_token_vocab
        new_pre_token_list: list[bytes] = []
        i = 0
        while(i < len(pre_token)):
            if i < len(pre_token) - 1 and merged_pair == (pre_token[i], pre_token[i + 1]):
                new_pre_token_list.append(b"".join(merged_pair))  # 把pair的两个token合并起来
                i = i + 1
            else:
                new_pre_token_list.append(pre_token[i])
            i = i + 1
        new_pre_token = tuple(new_pre_token_list)
        pre_token_vocab[new_pre_token] = pre_token_vocab[pre_token]
        pre_token_vocab.pop(pre_token, None)  # 在vocab中删除原有的pretoken

        # 更新 pair_count
        pre_token_count = count_pair_in_single_pre_token(pre_token)
        new_pre_token_count = count_pair_in_single_pre_token(new_pre_token)
        count_diff = _dict_sub(new_pre_token_count, pre_token_count)
        count_diff_accumulator = _dict_add(count_diff_accumulator, _dict_muli(count_diff, pre_token_vocab[new_pre_token]))
        
        # 更新 pair_inverted_index

        for pair, diff in count_diff.items():
            if diff > 0 and pre_token_count.get(pair, 0) == 0:
                # 把pretoken放到pair的set里
                if not pair in pair_inverted_index:
                    pair_inverted_index[pair] =set()
                pair_inverted_index[pair].add(new_pre_token)
            elif diff < 0 and new_pre_token_count.get(pair, 0) == 0:
                pair_inverted_index[pair].discard(pre_token)
            else:
                # 对于其它pair，即合并不影响的pair，也要把指向的pretoken更新
                pair_inverted_index[pair].discard(pre_token)
                pair_inverted_index[pair].add(new_pre_token)
    _dict_update_add(pair_count, count_diff_accumulator)

def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    

    # Pretokenize
    pre_token_vocab = pretokenize(input_path, special_tokens)

    # Merge
    merges: list[tuple[bytes, bytes]] = []  # 每次合并的pair（即统计出频次最多的pair）
    vocab_count = 256 + len(special_tokens)
    pair_count, pair_inverted_index = count_pair(pre_token_vocab)
    while(vocab_count < vocab_size):
        merged_pair = get_frequent_pair(pair_count)
        merges.append(merged_pair)
        # 更新
        update(pre_token_vocab, merged_pair, pair_inverted_index, pair_count)
        vocab_count += 1
    
    byte_256_tokens_list = [bytes([i]) for i in range(256)]
    special_tokens_list = [x.encode("utf-8") for x in special_tokens]
    merged_tokens_list = [b"".join(pair) for pair in merges]
    token_vocab_list = byte_256_tokens_list + special_tokens_list + merged_tokens_list
    token_vocab = {i: token for i, token in enumerate(token_vocab_list)}

    return (token_vocab, merges)