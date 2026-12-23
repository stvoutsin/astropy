# Licensed under a 3-clause BSD style license - see LICENSE.rst

import io

import numpy as np
import pytest

from astropy.io.misc.parquet import write_parquet_votable
from astropy.io.votable import is_voparquet, parse, parse_voparquet
from astropy.table import MaskedColumn, Table
from astropy.utils.exceptions import AstropyUserWarning

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def votable_xml(fields, data=""):
    return (
        '<?xml version="1.0"?>'
        '<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">'
        f"<RESOURCE><TABLE>{fields}{data}</TABLE></RESOURCE></VOTABLE>"
    ).encode()


def make_voparquet(content, arrow_table, version=b"1.0", row_group_size=None):
    """Write a VOParquet file to memory."""
    metadata = {
        b"IVOA.VOTable-Parquet.content": content,
        b"IVOA.VOTable-Parquet.version": version,
    }
    out = io.BytesIO()
    pq.write_table(
        arrow_table.replace_schema_metadata(metadata),
        out,
        row_group_size=row_group_size,
    )
    out.seek(0)
    return out


def read(fields, arrow_table):
    return parse_voparquet(
        make_voparquet(votable_xml(fields), arrow_table)
    ).get_first_table()


def test_keeps_votable_document():
    content = b"""<?xml version="1.0"?>
<VOTABLE version="1.4" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
  <RESOURCE type="results">
    <INFO name="QUERY_STATUS" value="OK"/>
    <TABLE>
      <FIELD name="obsid" datatype="char" arraysize="*"/>
      <FIELD name="ra" datatype="double" unit="deg" ucd="pos.eq.ra"/>
    </TABLE>
    <INFO name="QUERY_STATUS" value="OVERFLOW"/>
  </RESOURCE>
  <RESOURCE type="meta" utype="adhoc:service">
    <PARAM name="accessURL" datatype="char" arraysize="*" value="https://example.org/dl"/>
  </RESOURCE>
</VOTABLE>"""
    arrow_table = pa.table({"obsid": ["a", "b"], "ra": [10.0, None]})
    votable = parse_voparquet(make_voparquet(content, arrow_table))
    results, meta = votable.resources
    assert meta.utype == "adhoc:service"
    assert [info.value for info in results.infos] == ["OK", "OVERFLOW"]
    assert results.tables[0].nrows == 2
    table = results.tables[0].to_table()
    assert table["ra"].unit == "deg"
    assert table["ra"].meta["ucd"] == "pos.eq.ra"
    assert table["ra"].mask.tolist() == [False, True]
    assert table["obsid"].tolist() == ["a", "b"]


def test_not_voparquet():
    not_voparquet_file = io.BytesIO()
    pq.write_table(pa.table({"a": [1]}), not_voparquet_file)
    not_voparquet_file.seek(0)
    with pytest.raises(ValueError, match="Not a VOParquet file"):
        parse_voparquet(not_voparquet_file)


def test_column_count_mismatch():
    with pytest.raises(ValueError, match="2 FIELDs but the Parquet data has 1"):
        read(
            '<FIELD name="a" datatype="int"/><FIELD name="b" datatype="int"/>',
            pa.table({"a": [1]}),
        )


@pytest.mark.parametrize(
    "field, cells, arrow_array",
    [
        ('datatype="int"', ["1", "", "3"], pa.array([1, None, 3], pa.int32())),
        ('datatype="long"', ["1", "2"], pa.array([1, 2], pa.int32())),
        ('datatype="double"', ["1.5", "", "NaN"], pa.array([1.5, None, np.nan])),
        ('datatype="boolean"', ["T", "", "F"], pa.array([True, None, False])),
        ('datatype="char" arraysize="5"', ["ab", "abcde"], pa.array(["ab", "abcde"])),
        ('datatype="char" arraysize="*"', ["hello", "w"], pa.array(["hello", "w"])),
        ('datatype="unicodeChar" arraysize="*"', ["été"], pa.array(["été"])),
        (
            'datatype="double" arraysize="3"',
            ["1 2 3", "1 NaN 3"],
            pa.array([[1, 2, 3], [1, None, 3]], pa.list_(pa.float64(), 3)),
        ),
        (
            'datatype="short" arraysize="2x3"',
            ["1 2 3 4 5 6"],
            pa.array([[[1, 2], [3, 4], [5, 6]]], pa.list_(pa.list_(pa.int16(), 2), 3)),
        ),
        (
            'datatype="char" arraysize="3x2"',
            ["ab cd"],
            pa.array([["ab", "cd"]], pa.list_(pa.string(), 2)),
        ),
    ],
)
def test_same_as_tabledata(field, cells, arrow_array):
    fields = f'<FIELD name="c" {field}/>'
    rows = "".join(f"<TR><TD>{cell}</TD></TR>" for cell in cells)
    data = f"<DATA><TABLEDATA>{rows}</TABLEDATA></DATA>"

    expected = parse(io.BytesIO(votable_xml(fields, data))).get_first_table().array
    actual = read(fields, pa.table({"c": arrow_array})).array

    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual["c"].mask, expected["c"].mask)
    np.testing.assert_array_equal(actual["c"].data, expected["c"].data)


def test_null_rows():
    fields = (
        '<FIELD name="s" datatype="char" arraysize="*"/>'
        '<FIELD name="a" datatype="double" arraysize="2"/>'
    )
    arrow_table = pa.table(
        {
            "s": pa.array(["x", None]),
            "a": pa.array([[1, 2], None], pa.list_(pa.float64(), 2)),
        }
    )
    array = read(fields, arrow_table).array

    assert array["s"].mask.tolist() == [False, True]
    assert array["a"].mask.tolist() == [[False, False], [True, True]]


def test_values_null():
    field = '<FIELD name="a" datatype="int"><VALUES null="-99"/></FIELD>'
    array = read(field, pa.table({"a": pa.array([1, -99], pa.int32())})).array
    assert array["a"].mask.tolist() == [False, True]


def test_variable_length_arrays():
    arrow_array = pa.array([[1, None], None, [3]], pa.list_(pa.int32()))
    array = read(
        '<FIELD name="v" datatype="int" arraysize="*"/>', pa.table({"v": arrow_array})
    ).array

    assert array.mask["v"].tolist() == [False, True, False]
    # numpy.ma drops the mask of an array in an object cell, so use .data
    first = array.data["v"][0]
    assert first.dtype == np.int32
    assert first.mask.tolist() == [False, True]
    assert array.data["v"][2].tolist() == [3]


@pytest.mark.parametrize(
    "field, arrow_array",
    [
        ('datatype="int" arraysize="3"', pa.array([[7]], pa.list_(pa.int32(), 1))),
        ('datatype="int" arraysize="2x*"', pa.array([[1, 2]], pa.list_(pa.int32()))),
        ('datatype="char" arraysize="*"', pa.array([["a"]], pa.list_(pa.string()))),
        ('datatype="char" arraysize="*"', pa.array([b"a"])),
    ],
)
def test_field_does_not_match_column(field, arrow_array):
    with pytest.raises(ValueError, match="FIELD 'c' does not match its Parquet column"):
        read(f'<FIELD name="c" {field}/>', pa.table({"c": arrow_array}))


def test_unsafe_cast():
    with pytest.raises(TypeError, match="FIELD 'c': .* according to the rule 'safe'"):
        read('<FIELD name="c" datatype="int"/>', pa.table({"c": [1.5]}))


def test_is_voparquet(tmp_path):
    filename = tmp_path / "test.parquet"
    filename.write_bytes(
        make_voparquet(
            votable_xml('<FIELD name="a" datatype="long"/>'), pa.table({"a": [1]})
        ).getvalue()
    )
    assert is_voparquet(filename)

    plain = tmp_path / "plain.parquet"
    pq.write_table(pa.table({"a": [1]}), plain)
    assert not is_voparquet(plain)

    xml = tmp_path / "test.xml"
    xml.write_bytes(votable_xml(""))
    assert not is_voparquet(xml)

    with open(filename, "rb") as f:
        assert is_voparquet(f)
        assert f.tell() == 0


def test_unsupported_version():
    content = votable_xml('<FIELD name="a" datatype="long"/>')
    source = make_voparquet(content, pa.table({"a": [1]}), version=b"2.0")
    with pytest.warns(AstropyUserWarning, match="version 2.0 is not supported"):
        parse_voparquet(source)


def test_row_groups():
    fields = (
        '<FIELD name="a" datatype="double" arraysize="2"/>'
        '<FIELD name="v" datatype="int" arraysize="*"/>'
    )
    arrow_table = pa.table(
        {
            "a": pa.array([[1, 2], [3, 4], [5, 6]], pa.list_(pa.float64(), 2)),
            "v": pa.array([[1], [2, 3], [4]], pa.list_(pa.int32())),
        }
    )

    content = votable_xml(fields)
    source = make_voparquet(content, arrow_table, row_group_size=1)
    array = parse_voparquet(source).get_first_table().array

    assert array["a"].tolist() == [[1, 2], [3, 4], [5, 6]]
    assert [row.tolist() for row in array.data["v"]] == [[1], [2, 3], [4]]


def test_written_by_astropy(tmp_path):
    filename = tmp_path / "test.parquet"
    table = Table({"n": MaskedColumn([1, 2], mask=[False, True]), "s": ["a", "b"]})
    # write_parquet_votable fails unless every column has the same metadata keys
    write_parquet_votable(
        table, filename, metadata={"n": {"unit": "m"}, "s": {"unit": None}}
    )

    array = parse_voparquet(filename).get_first_table().array

    assert array["n"].tolist() == [1, None]
    assert array["s"].tolist() == ["a", "b"]


@pytest.mark.parametrize("tabledata_format", ["tabledata", "binary2"])
def test_write_to_xml(tabledata_format):
    fields = (
        '<FIELD name="i" datatype="int"/>'
        '<FIELD name="a" datatype="double" arraysize="2"/>'
        '<FIELD name="v" datatype="int" arraysize="*"/>'
    )
    arrow_table = pa.table(
        {
            "i": pa.array([1, None], pa.int32()),
            "a": pa.array([[1, 2], [3, None]], pa.list_(pa.float64(), 2)),
            "v": pa.array([[1], [2, 3]], pa.list_(pa.int32())),
        }
    )
    content = votable_xml(fields)
    votable = parse_voparquet(make_voparquet(content, arrow_table))

    out = io.BytesIO()
    votable.to_xml(out, tabledata_format=tabledata_format)
    out.seek(0)
    array = parse(out).get_first_table().array

    assert array["i"].mask.tolist() == [False, True]
    assert array["a"].mask.tolist() == [[False, False], [False, True]]
    assert [row.tolist() for row in array.data["v"]] == [[1], [2, 3]]
