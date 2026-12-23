# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""Checking pyarrow columns against VOTable FIELDs and converting them to numpy."""

import numpy as np

from .converters import _make_masked_array, converter_mapping


def _is_variable_list(arrow_type):
    import pyarrow as pa
    return pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type)


def field_matches(field, arrow_type):
    """
    Whether the arraysize of ``field`` matches the shape of a column of
    ``arrow_type``, and the column holds strings if ``field`` is a char.
    """
    import pyarrow as pa

    dimensions = []
    if _is_variable_list(arrow_type):
        dimensions.append("*")
        arrow_type = arrow_type.value_type
    while pa.types.is_fixed_size_list(arrow_type):
        dimensions.append(str(arrow_type.list_size))
        arrow_type = arrow_type.value_type
    # Fastest varying dimension first in VOTable.
    arrow_arraysize = "x".join(reversed(dimensions))

    arraysize = field.arraysize or ""
    if field.datatype in ("char", "unicodeChar"):
        if not (pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type)):
            return False
        # First dimension of a char arraysize is the string length.
        _, _, arraysize = arraysize.partition("x")
    if arraysize.endswith("*"):
        # VOTable allows "10*", Arrow only has "*".
        length, sep, _ = arraysize.rpartition("x")
        arraysize = f"{length}{sep}*"

    return arraysize == arrow_arraysize


def _to_numpy(arrow_array, dtype):
    """
    Return ``(data, mask)`` for an arrow array, with fixed size lists as extra
    dimensions.
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    null = arrow_array.is_null().to_numpy(zero_copy_only=False)

    if pa.types.is_fixed_size_list(arrow_array.type):
        n = len(arrow_array)
        size = arrow_array.type.list_size
        data, mask = _to_numpy(arrow_array.values, dtype)
        data = data.reshape(n, size, *data.shape[1:])
        mask = mask.reshape(n, size, *mask.shape[1:])
        mask[null] = True
        return data, mask

    if dtype.kind in "OU":
        strings = pc.fill_null(arrow_array, "").to_numpy(zero_copy_only=False)
        return strings.astype(dtype), null

    filled = pc.fill_null(arrow_array, False if dtype.kind == "b" else 0)
    data = filled.to_numpy(zero_copy_only=False).astype(dtype, casting="safe")

    # Like TABLEDATA a null float is NaN and a NaN is masked
    if dtype.kind in "fc":
        data[null] = np.nan
        null = null | np.isnan(data)

    return data, null


def column_to_numpy(arrow_column, field):
    """
    Return ``(data, mask)`` for the column of ``field`` in a TABLE array.
    """
    arrow_column = arrow_column.combine_chunks()
    is_variable_list = _is_variable_list(arrow_column.type)
    is_char_field = field.datatype in ("char", "unicodeChar")
    values = arrow_column.values if is_variable_list else arrow_column

    if is_char_field:
        # Width from the FIELD's arraysize, e.g. "(2,)U3" -> "U3" for "3x2"
        dtype = np.dtype(field.converter.format).base
    else:
        dtype = np.dtype(converter_mapping[field.datatype].format)

    data, mask = _to_numpy(values, dtype)

    # User provided VOTable field null value (not for strings)
    null_value = field.values.null
    if not is_char_field and null_value is not None:
        mask = mask | (data == null_value)

    if not is_variable_list:
        return data, mask

    # We have a variable list, build the rows via the arrow offsets
    offsets = arrow_column.offsets.to_numpy(zero_copy_only=False)
    rows = np.empty(len(arrow_column), dtype=object)
    for i in range(len(arrow_column)):
        start, stop = offsets[i], offsets[i + 1]
        rows[i] = _make_masked_array(data[start:stop], mask[start:stop])
    row_null = arrow_column.is_null().to_numpy(zero_copy_only=False)
    return rows, row_null
