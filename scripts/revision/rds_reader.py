"""A minimal, pure-Python reader for R serialization (RDS, XDR format, versions 2 and 3).

Written for the revision to read the public GSE234926 Seurat object without running R: the file is
treated as untrusted input, and this reader only decodes data. Language objects, closures and promises are
returned as inert structures and are never evaluated; byte-code is rejected.

Representation:
  RObject(type, value, attributes)  vectors (numpy arrays or lists), lists, S4 objects (value None)
  RSymbol(name)                     symbols
  RPairList(items, attributes)      pairlists, language objects and closures as (tag, value) pairs
  RSpecial(name)                    environments and other special references (contents not followed)

Helpers convert dgCMatrix objects to SciPy sparse matrices and data.frames to pandas DataFrames.
"""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

NILVALUE, EMPTYENV, BASEENV, GLOBALENV, UNBOUNDVALUE, MISSINGARG, BASENAMESPACE = 254, 242, 241, 253, 252, 251, 250
REFSXP, PERSISTSXP, PACKAGESXP, NAMESPACESXP = 255, 247, 248, 249
CLASSREFSXP, GENERICREFSXP, BCREPDEF, ALTREP_SXP, ATTRLANGSXP, ATTRLISTSXP = 246, 245, 244, 238, 240, 239
SYMSXP, LISTSXP, CLOSXP, ENVSXP, PROMSXP, LANGSXP, SPECIALSXP, BUILTINSXP, CHARSXP = 1, 2, 3, 4, 5, 6, 7, 8, 9
LGLSXP, INTSXP, REALSXP, CPLXSXP, STRSXP, DOTSXP, VECSXP, EXPRSXP, BCODESXP = 10, 13, 14, 15, 16, 17, 19, 20, 21
EXTPTRSXP, WEAKREFSXP, RAWSXP, S4SXP = 22, 23, 24, 25
PAIRLIST_TYPES = {LISTSXP, LANGSXP, CLOSXP, PROMSXP, DOTSXP, ATTRLANGSXP, ATTRLISTSXP}
NA_INTEGER = -2147483648


@dataclass
class RSymbol:
    name: str


@dataclass
class RSpecial:
    name: str


@dataclass
class RObject:
    type: int
    value: Any
    attributes: dict = field(default_factory=dict)

    def attr(self, name: str, default=None):
        return self.attributes.get(name, default)


@dataclass
class RPairList:
    type: int
    items: list
    attributes: dict = field(default_factory=dict)


class RdsReader:
    def __init__(self, handle, skip_tags: set[str] | None = None):
        self.handle = handle
        self.refs: list[Any] = []
        # Values stored under these tags (e.g. a dense "scale.data" matrix) are parsed but not kept.
        self.skip_tags = set(skip_tags or ())
        self.skip_depth = 0
        self.skipped: list[str] = []

    # ---- primitive readers
    def _read(self, n: int) -> bytes:
        data = self.handle.read(n)
        if len(data) != n:
            raise EOFError("unexpected end of RDS stream")
        return data

    def _discard(self, n: int) -> None:
        while n > 0:
            step = min(n, 64 * 1024 * 1024)
            self._read(step)
            n -= step

    def _int(self) -> int:
        return struct.unpack(">i", self._read(4))[0]

    def _length(self) -> int:
        n = self._int()
        if n == -1:
            high, low = self._int(), self._int()
            n = (high << 32) + low
        return n

    def _string_vec(self) -> list:
        if self._int() != 0:
            raise ValueError("unsupported string vector header")
        return [self.read_item() for _ in range(self._length())]

    # ---- items
    def read_item(self) -> Any:
        flags = self._int()
        return self._item(flags)

    def _attributes(self, item) -> dict:
        result = {}
        if isinstance(item, RPairList):
            for tag, value in item.items:
                key = tag.name if isinstance(tag, RSymbol) else str(tag)
                result[key] = value
        return result

    def _item(self, flags: int) -> Any:
        sexp = flags & 0xFF
        has_attr = bool(flags & (1 << 9))
        has_tag = bool(flags & (1 << 10))
        if sexp == NILVALUE:
            return None
        if sexp in (EMPTYENV, BASEENV, GLOBALENV, UNBOUNDVALUE, MISSINGARG, BASENAMESPACE):
            return RSpecial({EMPTYENV: "emptyenv", BASEENV: "baseenv", GLOBALENV: "globalenv",
                             UNBOUNDVALUE: "unbound", MISSINGARG: "missingarg",
                             BASENAMESPACE: "basenamespace"}[sexp])
        if sexp == REFSXP:
            index = flags >> 8
            if index == 0:
                index = self._int()
            return self.refs[index - 1]
        if sexp == PERSISTSXP:
            value = RSpecial("persist:" + "|".join(str(v) for v in self._string_vec()))
            self.refs.append(value)
            return value
        if sexp in (PACKAGESXP, NAMESPACESXP):
            value = RSpecial(("package:" if sexp == PACKAGESXP else "namespace:")
                             + "|".join(str(v) for v in self._string_vec()))
            self.refs.append(value)
            return value
        if sexp == SYMSXP:
            symbol = RSymbol(self.read_item())
            self.refs.append(symbol)
            return symbol
        if sexp == ENVSXP:
            self._int()  # locked
            env = RSpecial("environment")
            self.refs.append(env)
            self.read_item()  # enclosing environment
            self.read_item()  # frame
            self.read_item()  # hash table
            self.read_item()  # attributes
            return env
        if sexp in PAIRLIST_TYPES:
            return self._pairlist(flags)
        if sexp == EXTPTRSXP:
            value = RSpecial("externalptr")
            self.refs.append(value)
            self.read_item()
            self.read_item()
            if has_attr:
                self.read_item()
            return value
        if sexp == WEAKREFSXP:
            value = RSpecial("weakref")
            self.refs.append(value)
            if has_attr:
                self.read_item()
            return value
        if sexp in (SPECIALSXP, BUILTINSXP):
            name = self._read(self._int()).decode("latin-1")
            return RSpecial(f"builtin:{name}")
        if sexp == CHARSXP:
            n = self._int()
            if n == -1:
                return None
            raw = self._read(n)
            levels = flags >> 12
            return raw.decode("latin-1" if levels & 4 else "utf-8", errors="replace")
        if sexp == ALTREP_SXP:
            info = self.read_item()
            state = self.read_item()
            attributes = self.read_item()
            return self._altrep(info, state, self._attributes(attributes))
        if sexp == BCODESXP:
            raise ValueError("byte-code objects are not supported")
        if sexp in (CLASSREFSXP, GENERICREFSXP, BCREPDEF):
            raise ValueError(f"unsupported reference type {sexp}")
        # vector-like objects
        width = {LGLSXP: 4, INTSXP: 4, REALSXP: 8, CPLXSXP: 16}.get(sexp)
        if width is not None and self.skip_depth:
            n = self._length()
            self._discard(width * n)
            value = None
        elif sexp in (LGLSXP, INTSXP):
            n = self._length()
            value = np.frombuffer(self._read(4 * n), dtype=">i4").astype(np.int32)
        elif sexp == REALSXP:
            n = self._length()
            value = np.frombuffer(self._read(8 * n), dtype=">f8").astype(np.float64)
        elif sexp == CPLXSXP:
            n = self._length()
            pairs = np.frombuffer(self._read(16 * n), dtype=">f8").astype(np.float64)
            value = pairs[0::2] + 1j * pairs[1::2]
        elif sexp == STRSXP:
            value = [self.read_item() for _ in range(self._length())]
        elif sexp in (VECSXP, EXPRSXP):
            value = [self.read_item() for _ in range(self._length())]
        elif sexp == RAWSXP:
            value = self._read(self._length())
        elif sexp == S4SXP:
            value = None
        else:
            raise ValueError(f"unsupported SEXP type {sexp}")
        attributes = self._attributes(self.read_item()) if has_attr else {}
        return RObject(sexp, value, attributes)

    def _pairlist(self, flags: int) -> RPairList:
        kind = flags & 0xFF
        items: list = []
        attributes: dict = {}
        first = True
        while True:
            has_attr = bool(flags & (1 << 9))
            has_tag = bool(flags & (1 << 10))
            attr_item = self.read_item() if has_attr else None
            if first and attr_item is not None:
                attributes = self._attributes(attr_item)
            tag = self.read_item() if has_tag else None
            skip = isinstance(tag, RSymbol) and tag.name in self.skip_tags
            if skip:
                self.skip_depth += 1
                self.skipped.append(tag.name)
            try:
                car = self.read_item()
            finally:
                if skip:
                    self.skip_depth -= 1
            items.append((tag, car))
            first = False
            flags = self._int()
            if (flags & 0xFF) in PAIRLIST_TYPES:
                continue
            tail = self._item(flags)
            if tail is not None:
                items.append((RSymbol("<tail>"), tail))
            return RPairList(kind, items, attributes)

    def _altrep(self, info, state, attributes: dict) -> RObject:
        class_name = ""
        if isinstance(info, RPairList) and info.items and isinstance(info.items[0][1], RSymbol):
            class_name = info.items[0][1].name
        if class_name == "compact_intseq":
            n, start, step = (float(v) for v in state.value[:3])
            value = (start + step * np.arange(int(n))).astype(np.int32)
            return RObject(INTSXP, value, attributes)
        if class_name == "compact_realseq":
            n, start, step = (float(v) for v in state.value[:3])
            return RObject(REALSXP, start + step * np.arange(int(n)), attributes)
        if class_name == "deferred_string":
            base = state.items[0][1] if isinstance(state, RPairList) else state
            values = base.value if isinstance(base, RObject) else []
            return RObject(STRSXP, [None if v == NA_INTEGER else str(v) for v in values], attributes)
        if class_name.startswith("wrap_"):
            inner = state.value[0] if isinstance(state, RObject) and isinstance(state.value, list) else state
            if isinstance(inner, RObject):
                inner.attributes = {**inner.attributes, **attributes}
                return inner
        raise ValueError(f"unsupported ALTREP class {class_name!r}")


def _open_layers(path: Path):
    """Open a file and peel off any number of gzip, bzip2 or xz layers (GEO often gzips a gzipped RDS)."""
    import bz2
    import io
    import lzma

    handle = open(path, "rb")
    for _ in range(4):
        buffered = io.BufferedReader(handle) if not isinstance(handle, io.BufferedReader) else handle
        magic = buffered.peek(6)[:6]
        if magic[:2] == b"\x1f\x8b":
            handle = gzip.GzipFile(fileobj=buffered, mode="rb")
        elif magic[:3] == b"BZh":
            handle = bz2.BZ2File(buffered, mode="rb")
        elif magic == b"\xfd7zXZ\x00":
            handle = lzma.LZMAFile(buffered, mode="rb")
        else:
            return buffered
    raise ValueError("too many compression layers")


def read_rds(path: Path, skip_tags: set[str] | None = None) -> Any:
    with _open_layers(Path(path)) as handle:
        if handle.read(2) != b"X\n":
            raise ValueError("only XDR-format RDS files are supported")
        reader = RdsReader(handle, skip_tags=skip_tags)
        version = reader._int()
        reader._int()
        reader._int()
        if version == 3:
            reader._read(reader._int())
        elif version != 2:
            raise ValueError(f"unsupported serialization version {version}")
        return reader.read_item()


# ---- conversions
def r_class(obj) -> list:
    if isinstance(obj, (RObject, RPairList)):
        value = obj.attributes.get("class")
        if isinstance(value, RObject) and isinstance(value.value, list):
            return [str(v) for v in value.value]
    return []


def names(obj) -> list:
    value = obj.attributes.get("names") if isinstance(obj, RObject) else None
    return [str(v) for v in value.value] if isinstance(value, RObject) else []


def as_list(obj) -> dict:
    """A named R list as a Python dict."""
    return dict(zip(names(obj), obj.value))


def slot(obj, name: str):
    return obj.attributes.get(name)


def to_sparse(obj):
    """dgCMatrix (genes x cells) to a SciPy CSC matrix with its dimnames."""
    from scipy import sparse

    if "dgCMatrix" not in r_class(obj):
        raise TypeError(f"not a dgCMatrix: {r_class(obj)}")
    i, p, x = slot(obj, "i").value, slot(obj, "p").value, slot(obj, "x").value
    shape = tuple(int(v) for v in slot(obj, "Dim").value)
    matrix = sparse.csc_matrix((x, i, p), shape=shape)
    dimnames = slot(obj, "Dimnames").value
    rows = [str(v) for v in dimnames[0].value] if dimnames and dimnames[0] is not None else None
    cols = [str(v) for v in dimnames[1].value] if dimnames and dimnames[1] is not None else None
    return matrix, rows, cols


def to_frame(obj):
    """R data.frame to pandas DataFrame (factors become categoricals)."""
    import pandas as pd

    columns = {}
    for name, column in zip(names(obj), obj.value):
        values = column.value
        if "factor" in r_class(column):
            levels = [str(v) for v in column.attributes["levels"].value]
            codes = np.asarray(values, dtype=np.int64) - 1
            codes[codes < 0] = -1
            columns[name] = pd.Categorical.from_codes(codes, categories=levels)
        elif column.type == LGLSXP:
            columns[name] = pd.array(np.where(values == NA_INTEGER, pd.NA, values.astype(bool)), dtype="boolean")
        elif column.type == INTSXP:
            columns[name] = pd.array(np.where(values == NA_INTEGER, pd.NA, values), dtype="Int64")
        else:
            columns[name] = values
    frame = pd.DataFrame(columns)
    row_names = obj.attributes.get("row.names")
    if isinstance(row_names, RObject) and row_names.type == STRSXP:
        frame.index = [str(v) for v in row_names.value]
    return frame
