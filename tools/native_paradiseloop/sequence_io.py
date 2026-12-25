"""Exchange normalized Unicode rows and trained tables with the C++ trainer."""

from pathlib import Path
import os
import struct
import subprocess
import tempfile

import numpy as np

from meguviz_cac.paradiseloop_sequence import VOCAB


def write_texts(path, texts, labels):
    if not texts or len(texts) != len(labels):
        raise ValueError("expected equally many texts and binary labels")
    with path.open("wb") as stream:
        stream.write(struct.pack("<8sI", b"PLSQIN01", len(texts)))
        for text, label in zip(texts, labels):
            if label not in (0, 1):
                raise ValueError("expected a binary label")
            stream.write(struct.pack("<II", int(label), len(text)))
            stream.write(text.encode("utf-32-le", errors="surrogatepass"))


def read_model(path):
    with path.open("rb") as stream:
        model = read_sequence(stream)
        if stream.read(1):
            raise ValueError("trailing data in native sequence model")
        return model


def read_sequence(stream):
    entry = np.dtype([("key", "<u8"), ("counts", "<u4", (2,))])
    length = os.fstat(stream.fileno()).st_size

    def array(dtype, count):
        if np.dtype(dtype).itemsize * count > length - stream.tell():
            raise ValueError("truncated native sequence model")
        data = np.fromfile(stream, dtype=dtype, count=count)
        if len(data) != count:
            raise ValueError("truncated native sequence model")
        return data

    def size():
        return int(array("<u4", 1)[0])

    if stream.read(8) != b"PLSQMD01":
        raise ValueError("unknown native sequence format")
    n_chars = size()
    if n_chars > VOCAB - 2:
        raise ValueError("invalid native alphabet size")
    chars = array("<u4", n_chars)
    vocabulary = {chr(ch): i + 2 for i, ch in enumerate(chars)}
    raw = array("<u4", 2 * VOCAB).reshape(VOCAB, 2)
    unigrams = (raw + 0.5) / (raw.sum(axis=0) + 0.5 * VOCAB)
    tables = []
    for _ in range(3):
        joints = array(entry, size())
        contexts = array(entry, size())
        tables.append(
            dict(
                keys=joints["key"].copy(),
                counts=joints["counts"].copy(),
                contexts=contexts["key"].copy(),
                den=contexts["counts"].copy(),
            )
        )
    return dict(vocabulary=vocabulary, unigrams=unigrams, tables=tables)


def fit_native(executable, work, texts, labels):
    with tempfile.TemporaryDirectory(dir=work) as directory:
        pack = Path(directory) / "training.bin"
        model = Path(directory) / "sequence.bin"
        write_texts(pack, texts, labels)
        subprocess.run([str(executable), str(pack), str(model)], check=True, stdout=subprocess.DEVNULL)
        return read_model(model)
