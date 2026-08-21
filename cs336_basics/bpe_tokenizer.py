import os
from typing import Iterable, Iterator
from pydantic import Field
import regex as re
import line_profiler
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

from collections import defaultdict, Counter

from cachetools import LRUCache


from cs336_basics.pretokenization_example import find_chunk_boundaries


PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def process_chunk(
    input_path,
    start,
    end,
    special_tokens
) -> dict[tuple[bytes, ...], int]:
    local_vocab: dict[tuple[bytes, ...], int] = {}  # 词库，同时用于计数
    with open(input_path, "rb") as f:          
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
        sub_chunks = re.split("|".join([re.escape(special_token) for special_token in special_tokens]), chunk)

        # Run pre-tokenization on your chunk and store the counts for each pre-token
        pre_token_string_matches = (match for sub_chunk in sub_chunks for match in re.finditer(PAT, sub_chunk))
        for pre_token_string_match in pre_token_string_matches:
            pre_token_string = pre_token_string_match.group()
            pre_token = pre_token_string.encode("utf-8")
            pre_token = tuple([pre_token[i:i + 1] for i in range(len(pre_token))])
            local_vocab[pre_token] = local_vocab.get(pre_token, 0) + 1
    return local_vocab

def pretokenize(
    input_path: str | os.PathLike,
    special_tokens: list[str]
) -> dict[tuple[bytes, ...], int]:
    
    with open(input_path, "rb") as f:
        num_processes = 32
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

    # Parallelized implementation
    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = [
            executor.submit(
                process_chunk,
                input_path,
                start,
                end,
                special_tokens
            )
            for start, end in zip(boundaries[:-1], boundaries[1:])
        ]

        total_vocab = Counter() # pretoken_vocab 总词库
        for future in as_completed(futures):
            local_vocab = future.result()
            total_vocab.update(local_vocab)

    return total_vocab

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

    # ===== DEBUG / PROGRESS =====
    # 初始词表大小（为了进度显示）
    initial_vocab_count = vocab_count
    progress = 0.0
    # ============================

    while(vocab_count < vocab_size):
        merged_pair = get_frequent_pair(pair_count)
        merges.append(merged_pair)
        # 更新
        update(pre_token_vocab, merged_pair, pair_inverted_index, pair_count)
        vocab_count += 1

        # ===== DEBUG / PROGRESS =====
        # 进度显示
        new_progress = (vocab_count - initial_vocab_count) / (vocab_size - initial_vocab_count)
        if new_progress - progress >= 0.01:
            # print(f"progress: {new_progress * 100}%")
            progress = new_progress
        # ============================


    byte_256_tokens_list = [bytes([i]) for i in range(256)]
    special_tokens_list = [x.encode("utf-8") for x in special_tokens]
    merged_tokens_list = [b"".join(pair) for pair in merges]
    token_vocab_list = byte_256_tokens_list + special_tokens_list + merged_tokens_list
    token_vocab = {i: token for i, token in enumerate(token_vocab_list)}

    return (token_vocab, merges)


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = dict(vocab)
        self.merge_ranks = {merge: rank for rank, merge in enumerate(merges)}  # 用字典存储merge，value表示优先级
        self.special_tokens = special_tokens
        # 补上新的special token
        if special_tokens is not None:
            for special_token in special_tokens:
                special_token_bytes = special_token.encode("utf-8")
                if special_token_bytes not in self.vocab.values():
                    self.vocab[max(vocab.keys()) + 1] = special_token_bytes

        # 构造反向索引
        self.token_to_id: dict[bytes, int] = {}
        for id, token in self.vocab.items():
            self.token_to_id[token] = id

        # special token的特别反向索引(从str直接到id)
        if special_tokens is not None:
            self.special_token_to_id: dict[str, int] = {}
            for special_token in special_tokens:
                self.special_token_to_id[special_token] = self.token_to_id[special_token.encode("utf-8")]

        # 初始化encode时的缓存
        self.string_to_ids_cache: dict[str, list[int]] = LRUCache(maxsize=100_000)

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None
    ):
        with open(vocab_filepath, "r", encoding="utf-8") as f:
            vocab_raw: dict[int, str] = json.load(f)
            vocab = {int(id): bytes.fromhex(token) for id, token in vocab_raw.items()}

        with open(merges_filepath, "r", encoding="utf-8") as f:
            merges_raw: list[list[str]] = json.load(f)
            merges = [(bytes.fromhex(first), bytes.fromhex(sec)) for first, sec in merges_raw]

        return cls(vocab, merges, special_tokens)

    @staticmethod
    def _merge_bytes_by_specific_pair(
        pre_token: list[bytes],
        pair_to_merge: tuple[bytes, bytes]
    ) -> list[bytes]:
        new_pre_token = []
        i = 0
        while i < len(pre_token):
            if i < len(pre_token) - 1 and pair_to_merge == (pre_token[i], pre_token[i + 1]):
                new_pre_token.append(b"".join(pair_to_merge))
                i = i + 2
            else:
                new_pre_token.append(pre_token[i])
                i = i + 1
        return new_pre_token

    def _merge_bytes(
        self,
        pre_token: list[bytes]
    ) -> list[bytes]:
        # updated_pre_token = pre_token
        # for merge in self.merges:
        #     pre_token = updated_pre_token
        #     new_pre_token = []
        #     i = 0
        #     while i < len(pre_token):
        #         if i < len(pre_token) - 1 and merge == (pre_token[i], pre_token[i + 1]):
        #             new_pre_token.append(b"".join(merge))
        #             i = i + 2
        #         else:
        #             new_pre_token.append(pre_token[i])
        #             i = i + 1
        #     updated_pre_token = new_pre_token
        # return updated_pre_token
        current_tokens = pre_token
        while(True):
            matched_pair, rank = None, float('inf')
            for pair in zip(current_tokens[:-1], current_tokens[1:]):
                if pair in self.merge_ranks and self.merge_ranks[pair] < rank:
                    matched_pair, rank = pair, self.merge_ranks[pair]
            if matched_pair == None:  # 循环结束条件：已经没有pair是可以合并的
                break
            # 合并
            current_tokens = self._merge_bytes_by_specific_pair(current_tokens, matched_pair)
        return current_tokens

        
    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        if self.special_tokens is not None:
            sorted_special_tokens = sorted(self.special_tokens, key=len, reverse=True)
            pattern = "|".join([re.escape(special_token) for special_token in sorted_special_tokens])
            chunks = re.split(f"({pattern})", text)
        else:
            chunks = [text]
        for chunk in chunks:
            if self.special_tokens is not None and chunk in self.special_tokens:  # chunk是special_token
                if chunk in self.special_token_to_id.keys():
                    ids.append(self.special_token_to_id[chunk])
            else:  # 正常片段
                matches = re.finditer(PAT, chunk)

                for match in matches:  # 逐个pretoken
                    pre_token_string = match.group()
                    if pre_token_string in self.string_to_ids_cache:  # 缓存命中
                        ids.extend(self.string_to_ids_cache[pre_token_string])
                    else:
                        pre_token_bytes = pre_token_string.encode("utf-8")
                        pre_token_bytes_list = list([pre_token_bytes[i:i + 1] for i in range(len(pre_token_bytes))])
                        byte_tokens = self._merge_bytes(pre_token_bytes_list)
                        token_ids = [self.token_to_id[token] for token in byte_tokens]
                        ids.extend(token_ids)
                        self.string_to_ids_cache[pre_token_string] = token_ids
        return ids                

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            yield from self.encode(text)

    def decode(self, ids: list[int]) -> str:
        byte_tokens = [self.vocab[id] for id in ids]

        text = b"".join(byte_tokens).decode("utf-8", errors='replace')
        return text
            


