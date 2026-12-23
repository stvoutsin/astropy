# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Reading VOParquet files, Parquet files with a VOTable in their metadata."""

import io
import os
import warnings

from astropy.io.misc.parquet import get_pyarrow, parquet_identify
from astropy.utils.data import get_readable_fileobj
from astropy.utils.exceptions import AstropyUserWarning

from .table import parse

__all__ = ["is_voparquet", "parse_voparquet"]

_VOPARQUET_CONTENT = b"IVOA.VOTable-Parquet.content"
_VOPARQUET_VERSION = b"IVOA.VOTable-Parquet.version"
_SUPPORTED_VERSION = b"1.0"


def is_voparquet(source):
    """
    Determine if a file is VOParquet.

    Parameters
    ----------
    source : path-like or file-like
        Path or file object. If file, it must be opened in binary mode, be
        seekable and be at the start of the file.

    Returns
    -------
    is_voparquet : bool
        Returns `True` if the given file is a VOParquet file.
    """
    _, pq = get_pyarrow()

    if isinstance(source, (str, os.PathLike)):
        source = os.path.expanduser(source)

    with get_readable_fileobj(source, encoding="binary") as fileobj:
        if not parquet_identify("read", None, fileobj):
            return False

        position = fileobj.tell()
        with pq.ParquetFile(fileobj) as parquet_file:
            metadata = parquet_file.metadata.metadata or {}
        fileobj.seek(position)

    return _VOPARQUET_CONTENT in metadata


def parse_voparquet(source, *, verify=None, filename=None):
    """
    Parses a VOParquet file, and returns a
    `~astropy.io.votable.tree.VOTableFile` object.

    A VOParquet file is a Parquet file with a VOTable in its metadata that
    describes the columns. The Parquet data is read into the first ``TABLE``
    of the VOTable, which must have one ``FIELD`` for each Parquet column, in
    the same order.

    This requires `pyarrow <https://arrow.apache.org/docs/python/>`_.

    Parameters
    ----------
    source : path-like or file-like
        Path or file object of a VOParquet file. If file, it must be opened
        in binary mode.

    verify : {'ignore', 'warn', 'exception'}, optional
        Passed on to `~astropy.io.votable.parse`.

    filename : str, optional
        A filename, URL or other identifier to use in error messages. The
        default is the path of ``source``, if it is a path.

    Returns
    -------
    votable : `~astropy.io.votable.tree.VOTableFile` object

    Raises
    ------
    ValueError
        If the file is not a VOParquet file, or if the ``FIELD`` elements do
        not match the Parquet columns.
    TypeError
        If the numbers in a Parquet column cannot be safely cast to the
        datatype of their ``FIELD``.

    See Also
    --------
    is_voparquet
    """
    _, pq = get_pyarrow()

    if isinstance(source, (str, os.PathLike)):
        source = os.path.expanduser(source)
        if filename is None:
            filename = source

    with (
        get_readable_fileobj(source, encoding="binary") as fileobj,
        pq.ParquetFile(fileobj) as parquet_file,
    ):
        metadata = parquet_file.metadata.metadata or {}
        if _VOPARQUET_CONTENT not in metadata:
            raise ValueError(
                "Not a VOParquet file: the Parquet metadata has no "
                f"{_VOPARQUET_CONTENT.decode()}"
            )

        version = metadata.get(_VOPARQUET_VERSION)
        if version not in (None, _SUPPORTED_VERSION):
            warnings.warn(
                f"VOParquet version {version.decode()} is not supported, "
                f"reading it as version {_SUPPORTED_VERSION.decode()}",
                AstropyUserWarning,
            )

        content = io.BytesIO(metadata[_VOPARQUET_CONTENT])
        votable = parse(content, verify=verify, filename=filename)
        votable.get_first_table()._parse_arrow(parquet_file.read())

    return votable
