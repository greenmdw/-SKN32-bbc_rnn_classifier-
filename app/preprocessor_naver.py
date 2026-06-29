"""네이버 한글 뉴스 제목 전처리, 토큰화, 패딩, 라벨 인코딩을 담당하는 모듈."""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np

# 한국어 뉴스 제목에서 자주 등장하지만 분류 기여도가 낮은 한국어 불용어(Stopwords) 정의
STOP_WORDS = {
    "이", "그", "저", "것", "들", "의", "를", "을", "에", "게", "에서", "과", "와", "한", "로", "으로",
    "고", "인", "등", "및", "제", "속보", "개최", "출시", "발표", "추진", "정부", "대통령"
}


def clean_text(text: str, remove_stopwords: bool = True) -> str:
    """한글 뉴스 제목에서 특수문자와 불필요한 단어를 제거하고 토큰 단위로 정제한다."""

    # 1. 한글(가-힣), 영문(a-z), 숫자(0-9) 및 공백만 남기고 모든 문장부호([속보], 따옴표, 온점 등)를 공백으로 치환
    text = text.lower()
    text = re.sub(r"[^가-힣a-z0-9\s]", " ", text)

    # 2. 공백 기준으로 1차 분리 (실무 어절 단위 토큰화)
    # 팁: 자바 기반 KoNLPy 의존성 없이 가볍게 정규표현식과 어절 기반으로 구동되도록 최적화했습니다.
    tokens = text.split()

    # 3. 불용어(Stopwords) 제거
    if remove_stopwords:
        tokens = [w for w in tokens if w not in STOP_WORDS]

    return " ".join(tokens)


def build_vocab(texts: Sequence[str], max_vocab: int) -> Dict[str, int]:
    """학습 데이터에서 자주 등장한 한글 단어를 정수 인덱스로 매핑하는 사전을 만든다."""

    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(text.split())

    # 빈도수 상위 (max_vocab - 2)개 단어 추출 (PAD=0, OOV=1 자리를 남겨두기 위함)
    most_common = counter.most_common(max_vocab - 2)

    # 영문 사전과 동일한 규칙으로 토큰 예약
    vocab = {"<PAD>": 0, "<OOV>": 1}

    for index, (word, _) in enumerate(most_common, start=2):
        vocab[word] = index

    return vocab


def texts_to_sequences(texts: Sequence[str], vocab: Dict[str, int]) -> List[List[int]]:
    """정제된 한글 문장 목록을 단어 사전 기반의 정수 토큰 시퀀스로 변환한다."""

    sequences: List[List[int]] = []
    for text in texts:
        # 단어가 사전에 있으면 인덱스 반환, 없으면 모르는 단어 처리(<OOV> = 1)
        seq = [vocab.get(word, vocab["<OOV>"]) for word in text.split()]
        sequences.append(seq)

    return sequences


def pad_sequences(sequences: Sequence[Sequence[int]], max_len: int) -> np.ndarray:
    """서로 다른 길이의 정수 시퀀스를 앞쪽 0 패딩(Pre-Padding) 기반의 동일한 길이 2차원 배열로 맞춘다."""

    # 1. 모든 값이 0으로 채워진 [데이터개수, max_len] 크기의 넘파이 행렬 생성
    padded = np.zeros((len(sequences), max_len), dtype=np.int64)

    for i, seq in enumerate(sequences):
        # max_len보다 길면 뒤쪽 단어들 위주로 잘라냄 (Pre-truncating)
        truncated = list(seq)[-max_len:]

        # LSTM이 의미를 유실하지 않도록 행렬의 우측(뒤쪽) 끝에 딱 붙여 채워 넣음 (Pre-Padding)
        if truncated:
            padded[i, -len(truncated):] = truncated

    return padded


def encode_labels(labels: Sequence[str]) -> Tuple[np.ndarray, Dict[str, int], Dict[int, str]]:
    """문자열로 된 한글 카테고리(정치, 경제 등)를 정수 라벨로 가나다순 인코딩한다."""

    # 한글 카테고리명을 정렬하여 중복 제거 후 고유 ID 할당 (예: 경제->0, 정치->1, 사회->2 ...)
    label_to_id = {label: idx for idx, label in enumerate(sorted(set(labels)))}
    id_to_label = {idx: label for label, idx in label_to_id.items()}

    encoded = np.array([label_to_id[label] for label in labels], dtype=np.int64)

    return encoded, label_to_id, id_to_label