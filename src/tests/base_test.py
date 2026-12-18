"""Base class for testing with different servers"""

from __future__ import annotations

import os
import stat
from collections.abc import Generator
from urllib.parse import urlencode

import h5py
import numpy as np
import pytest
from conftest import BaseServer
from utils import decode_array_response, decode_response

from h5grove.models import LinkResolution


class BaseTestEndpoints:
    """Base class for tests of different endpoints"""

    @pytest.fixture
    def server(self) -> Generator[BaseServer, None, None]:
        """Override in subclass with a fixture providing a :class:`BaseServer`"""
        raise NotImplementedError()

    def test_ping(self, server):
        """Test / endpoint used for checking server status"""
        get_response = server.get("/")
        assert get_response.content == b"ok"

    def test_attr_on_root(self, server):
        """Test /attr endpoint on root group"""
        # Test condition
        tested_h5entity_path = "/"
        nx_attributes = {
            "NX_class": "NXRoot",
            "default": "entry",
        }
        attributes = {
            **nx_attributes,
            "HDF_VERSION": h5py.version.hdf5_version,
        }

        filename = "test.h5"
        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            for name, value in attributes.items():
                h5file.attrs[name] = value

        response = server.get(f"/attr?file={filename}&path={tested_h5entity_path}")
        retrieved_attributes = decode_response(response)

        assert retrieved_attributes == attributes

        # Test attr_keys query parameter by getting only NX attributes
        response = server.get(
            f"/attr?file={filename}&path={tested_h5entity_path}{''.join(f'&attr_keys={k}' for k in nx_attributes.keys())}"
        )
        retrieved_attributes = decode_response(response)
        assert retrieved_attributes == nx_attributes

    @pytest.mark.parametrize("byteorder", ("<", ">"))
    @pytest.mark.parametrize("scalar", (False, True))
    def test_json_on_compound_with_array_fields(self, server, byteorder, scalar):
        data = np.array(
            [(10, [1, -2, 256, 65536], [1.5, 2.25, -3.5])],
            dtype=[
                ("id", "i4"),
                ("integers", f"{byteorder}i4", (4,)),
                ("floats", f"{byteorder}f4", (3,)),
            ],
        )
        expected = [[10, [1, -2, 256, 65536], [1.5, 2.25, -3.5]]]
        if scalar:
            data = data[0]
            expected = expected[0]

        filename = "test.h5"
        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            dataset = h5file.create_dataset("compound", data=data)
            dataset.attrs["values"] = data

        response = server.get(f"/data?file={filename}&path=/compound")
        assert decode_response(response) == expected

        response = server.get(f"/attr?file={filename}&path=/compound")
        assert decode_response(response) == {"values": expected}

        # JSON conversion must not alter the byte order of stored or binary data.
        binary_response = server.get(f"/data?file={filename}&path=/compound&format=bin")
        assert binary_response.content == data.tobytes()

    @pytest.mark.parametrize("format_arg", ("json", "bin", "npy", "csv", "tiff"))
    def test_data_on_array_with_format(self, server, format_arg):
        """Test /data endpoint on array dataset"""
        # Test condition
        tested_h5entity_path = "/entry/image"
        data = np.random.random((128, 128))

        filename = "test.h5"
        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            h5file[tested_h5entity_path] = data

        response = server.get(
            f"/data?{urlencode({'file': filename, 'path': tested_h5entity_path, 'format': format_arg})}"
        )
        retrieved_data = decode_array_response(
            response, format_arg, data.dtype.str, data.shape
        )

        assert np.array_equal(retrieved_data, data)

    @pytest.mark.parametrize("format_arg", ("json", "bin", "npy"))
    def test_data_on_scalar_with_format(self, server, format_arg):
        """Test /data endpoint on scalar dataset"""
        # Test condition
        tested_h5entity_path = "/entry/scalar"
        data = 5

        filename = "test.h5"
        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            dset = h5file.create_dataset(tested_h5entity_path, data=data)
            dtype = dset.dtype
            shape = dset.shape

        response = server.get(
            f"/data?{urlencode({'file': filename, 'path': tested_h5entity_path, 'format': format_arg})}"
        )
        retrieved_data = decode_array_response(response, format_arg, dtype.str, shape)

        assert np.array_equal(retrieved_data, data)

    @pytest.mark.parametrize("format_arg", ("npy", "bin"))
    def test_data_on_array_with_dtype_safe(
        self,
        server,
        format_arg,
    ):
        """Test /data endpoint on array dataset with dtype=safe"""
        # Test condition
        tested_h5entity_path = "/entry/image"
        data = np.random.random((128, 128)).astype(">f2")
        # No Float16Array in JS => converted to float32

        filename = "test.h5"
        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            h5file[tested_h5entity_path] = data

        response = server.get(
            f"/data?{urlencode({'file': filename, 'path': tested_h5entity_path, 'format': format_arg, 'dtype': 'safe'})}"
        )

        retrieved_data = decode_array_response(response, format_arg, "<f4", data.shape)
        assert np.array_equal(retrieved_data, data)

    @pytest.mark.parametrize("byteorder", ("<", ">"))
    @pytest.mark.parametrize("selected", (False, True))
    @pytest.mark.parametrize(
        ("dtype_code", "value"),
        (
            ("i2", -257),
            ("u8", 2**53 + 1),
            ("f2", 1.5),
            ("f4", 0.1),
            ("c16", 1.25 - 2.5j),
        ),
    )
    def test_scalar_byte_order(self, server, byteorder, selected, dtype_code, value):
        dtype = np.dtype(byteorder + dtype_code)
        data = np.array([value, value] if selected else value, dtype=dtype)
        expected = data[0] if selected else data[()]
        filename = "test.h5"
        with h5py.File(server.served_directory / filename, "w") as h5file:
            h5file.create_dataset("values", data=data)

        query = {"file": filename, "path": "/values"}
        if selected:
            query["selection"] = "0"
        for dtype_arg in ("origin", "safe"):
            wire_dtype = dtype if dtype_arg == "origin" else dtype.newbyteorder("<")
            if dtype_arg == "safe" and dtype_code == "f2":
                wire_dtype = np.dtype("<f4")
            for flatten in (False, True):
                for format_arg in ("bin", "npy", "json"):
                    response = server.get(
                        "/data?"
                        + urlencode(
                            dict(
                                query,
                                dtype=dtype_arg,
                                flatten=flatten,
                                format=format_arg,
                            )
                        )
                    )
                    if format_arg == "json":
                        result = decode_response(response)
                        if dtype.kind == "c":
                            assert result == [expected.real, expected.imag]
                        elif dtype.kind in "iu":
                            assert result == int(expected)
                        else:
                            assert result == pytest.approx(expected)
                    else:
                        result = decode_array_response(
                            response, format_arg, wire_dtype.str, ()
                        )
                        assert result.shape == ()
                        assert result.dtype == wire_dtype
                        assert result == expected
                        if format_arg == "bin":
                            assert (
                                response.content
                                == np.asarray(expected, dtype=wire_dtype).tobytes()
                            )

    @pytest.mark.parametrize("format_arg", ("json", "npy"))
    def test_data_on_slice_with_format_and_flatten(self, server, format_arg):
        """Test /data endpoint on array dataset with flatten"""
        # Test condition
        tested_h5entity_path = "/entry/image"
        data = np.random.random((128, 128))

        filename = "test.h5"
        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            h5file[tested_h5entity_path] = data

        response = server.get(
            f"/data?{urlencode({'file': filename, 'path': tested_h5entity_path, 'selection': '100,0', 'format': format_arg, 'flatten': True})}"
        )
        retrieved_data = np.asarray(decode_response(response, format_arg))

        assert retrieved_data - data[100, 0] < 1e-8

    def test_data_on_bool(self, server):
        """Test /data endpoint on boolean dataset with format=bin"""
        tested_h5entity_path = "/bool"
        data = np.array([True, False, True, True])

        filename = "test.h5"
        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            dset = h5file.create_dataset(tested_h5entity_path, data=data)
            dtype = dset.dtype
            shape = dset.shape

        response = server.get(
            f"/data?{urlencode({'file': filename, 'path': tested_h5entity_path, 'format': 'bin'})}"
        )

        content_type = response.find_header_value("content-type")
        assert content_type == "application/octet-stream"

        retrieved_data = decode_array_response(response, "bin", dtype.str, shape)
        assert np.array_equal(retrieved_data, data)

    def test_data_on_opaque(self, server):
        """Test /data endpoint on opaque dataset with format=bin"""
        tested_h5entity_path = "/opaque"
        data = np.void(b"\x00")

        filename = "test.h5"
        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            h5file[tested_h5entity_path] = data

        response = server.get(
            f"/data?{urlencode({'file': filename, 'path': tested_h5entity_path, 'format': 'bin'})}"
        )

        content_type = response.find_header_value("content-type")
        assert content_type == "application/octet-stream"

        retrieved_data = np.void(response.content)
        assert np.array_equal(retrieved_data, data)

    def test_meta_on_datatype(self, server):
        """Test /meta endpoint on a committed datatype"""
        filename = "test.h5"

        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            h5file["committed_type"] = np.dtype("<f8")

        response = server.get(f"/meta?file={filename}&path=/committed_type")
        content = decode_response(response)

        assert content == {
            "attributes": [],
            "kind": "datatype",
            "name": "committed_type",
            "type": {"class": 1, "dtype": "<f8", "size": 8, "order": 0},
        }

    def test_meta_on_chunked_compressed_dataset(self, server):
        """Test /meta endpoint on a chunked and compressed dataset"""
        filename = "test.h5"
        tested_h5entity_path = "/data"

        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            h5file.create_dataset(
                tested_h5entity_path,
                data=np.arange(100).reshape(10, 10),
                compression="gzip",
                shuffle=True,
                dtype="<f8",
                chunks=(5, 5),
            )

        response = server.get(f"/meta?file={filename}&path={tested_h5entity_path}")
        content = decode_response(response)

        assert content == {
            "attributes": [],
            "chunks": [5, 5],
            "filters": [{"id": 2, "name": "shuffle"}, {"id": 1, "name": "deflate"}],
            "kind": "dataset",
            "name": "data",
            "shape": [10, 10],
            "type": {"class": 1, "dtype": "<f8", "size": 8, "order": 0},
        }

    def test_meta_on_compound_dataset(self, server):
        """Test /meta endpoint on a chunked and compressed dataset"""
        filename = "test.h5"
        tested_h5entity_path = "/dogs"

        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            h5file.create_dataset(
                tested_h5entity_path,
                data=np.array(
                    [("Rex", 9, 81.0), ("Fido", 3, 27.0)],
                    dtype=[("name", "S10"), ("age", "i4"), ("weight", "f4")],
                ),
            )

        response = server.get(f"/meta?file={filename}&path={tested_h5entity_path}")
        content = decode_response(response)

        assert content == {
            "attributes": [],
            "chunks": None,
            "filters": None,
            "kind": "dataset",
            "name": "dogs",
            "shape": [2],
            "type": {
                "class": 6,
                "dtype": {"age": "<i4", "name": "|S10", "weight": "<f4"},
                "size": 18,
                "members": [
                    {
                        "name": "name",
                        "class": 3,
                        "dtype": "|S10",
                        "size": 10,
                        "cset": 0,
                        "strpad": 1,
                        "vlen": False,
                    },
                    {
                        "name": "age",
                        "class": 0,
                        "dtype": "<i4",
                        "size": 4,
                        "order": 0,
                        "sign": 1,
                    },
                    {
                        "name": "weight",
                        "class": 1,
                        "dtype": "<f4",
                        "size": 4,
                        "order": 0,
                    },
                ],
            },
        }

    def test_meta_on_compound_dataset_with_advanced_types(self, server):
        """Test /meta endpoint on compound dataset with advanced types"""
        filename = "test.h5"
        tested_h5entity_path = "/foo"

        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            opaque = np.void(b"\x00\x11\x22")

            for_ref = h5file.create_dataset("/bar", data=0)

            h5file.create_dataset(
                tested_h5entity_path,
                data=np.array(
                    [
                        (
                            opaque,
                            42,
                            np.array(["bar"], h5py.string_dtype()),
                            np.array([0], np.uint64),
                            for_ref.ref,
                        )
                    ],
                    dtype=[
                        ("opaque", opaque.dtype),
                        ("enum", h5py.enum_dtype({"H2G2": 42})),
                        ("arr", h5py.string_dtype(), (1,)),
                        ("vlen", h5py.vlen_dtype(np.uint64)),
                        ("ref", h5py.ref_dtype),
                    ],
                ),
            )

        response = server.get(f"/meta?file={filename}&path={tested_h5entity_path}")
        content = decode_response(response)

        assert content == {
            "attributes": [],
            "chunks": None,
            "filters": None,
            "kind": "dataset",
            "name": "foo",
            "shape": [1],
            "type": {
                "class": 6,
                "dtype": {
                    "opaque": "|V3",
                    "enum": "|u1",
                    "arr": "|V8",
                    "vlen": "|O",
                    "ref": "|O",
                },
                "size": 36,
                "members": [
                    {
                        "name": "opaque",
                        "class": 5,
                        "dtype": "|V3",
                        "size": 3,
                        "tag": "",
                    },
                    {
                        "name": "enum",
                        "class": 8,
                        "dtype": "|u1",
                        "size": 1,
                        "members": {"H2G2": 42},
                        "base": {
                            "class": 0,
                            "dtype": "|u1",
                            "size": 1,
                            "order": 0,
                            "sign": 0,
                        },
                    },
                    {
                        "name": "arr",
                        "class": 10,
                        "dtype": "|V8",
                        "size": 8,
                        "dims": [1],
                        "base": {
                            "class": 3,
                            "dtype": "|O",
                            "size": 8,
                            "cset": 1,
                            "strpad": 0,
                            "vlen": True,
                        },
                    },
                    {
                        "name": "vlen",
                        "class": 9,
                        "dtype": "|O",
                        "size": 16,
                        "base": {
                            "class": 0,
                            "dtype": "<u8",
                            "order": 0,
                            "sign": 0,
                            "size": 8,
                        },
                    },
                    {"name": "ref", "class": 7, "dtype": "|O", "size": 8},
                ],
            },
        }

    def test_meta_on_group(self, server):
        """Test /meta endpoint on a group"""
        # Test condition
        tested_h5entity_path = "/"
        attributes = {"NX_class": "NXRoot", "default": "entry"}
        children = ["data", "group"]

        filename = "test.h5"
        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            for name, value in attributes.items():
                h5file.attrs[name] = value
            h5file.create_group("group")
            h5file["data"] = np.arange(10)

        response = server.get(f"/meta?file={filename}&path={tested_h5entity_path}")
        content = decode_response(response)
        retrieved_attr_name = [attr["name"] for attr in content["attributes"]]
        retrieved_children_name = [child["name"] for child in content["children"]]

        assert retrieved_attr_name == list(attributes.keys())
        assert retrieved_children_name == children

    @pytest.mark.parametrize(
        "resolve_links",
        (LinkResolution.NONE, LinkResolution.ONLY_VALID, LinkResolution.ALL),
    )
    def test_meta_on_valid_ext_link(self, server, resolve_links):
        source_file = "source.h5"
        with h5py.File(server.served_directory / "source.h5", mode="w") as h5file:
            data = np.arange(10, dtype="<f8")
            h5file.create_dataset("data", data=data)

        filename = "link.h5"
        with h5py.File(server.served_directory / "link.h5", mode="w") as h5file:
            h5file["ext_link"] = h5py.ExternalLink(source_file, "data")

        response = server.get(
            f"/meta?{urlencode({'file': filename, 'path': '/ext_link', 'resolve_links': resolve_links.value})}"
        )
        content = decode_response(response)

        # Valid link is not resolved only if link resolution is 'none'.
        if resolve_links == LinkResolution.NONE:
            assert content == {
                "kind": "external_link",
                "name": "ext_link",
                "target_file": "source.h5",
                "target_path": "data",
            }
        else:
            assert content == {
                "attributes": [],
                "chunks": None,
                "filters": None,
                "kind": "dataset",
                "name": "ext_link",
                "shape": [10],
                "type": {"class": 1, "dtype": "<f8", "order": 0, "size": 8},
            }

    def test_stats_on_negative_scalar(self, server):
        tested_h5entity_path = "/entry/data"
        h5data = -10
        expected_stats = {
            "strict_positive_min": None,
            "positive_min": None,
            "min": -10,
            "max": -10,
            "mean": -10,
            "std": 0,
        }

        filename = "test.h5"
        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            h5file[tested_h5entity_path] = h5data

        response = server.get(f"/stats?file={filename}&path={tested_h5entity_path}")
        retrieved_stats = decode_response(response)
        assert retrieved_stats == expected_stats

    def test_stats_on_empty_array(self, server):
        tested_h5entity_path = "/entry/data"
        h5data = []
        expected_stats = {
            "strict_positive_min": None,
            "positive_min": None,
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
        }

        filename = "test.h5"
        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            h5file[tested_h5entity_path] = h5data

        response = server.get(f"/stats?file={filename}&path={tested_h5entity_path}")
        retrieved_stats = decode_response(response)
        assert retrieved_stats == expected_stats

    def test_stats_on_array(self, server):
        tested_h5entity_path = "/entry/data"
        h5data = [-10, -5, -1, 0, 1, 5, 10, np.nan, np.inf]
        expected_stats = {
            "strict_positive_min": 1,
            "positive_min": 0,
            "min": -10,
            "max": 10,
            "mean": 0.0,
            "std": 6.0,
        }

        filename = "test.h5"
        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            h5file[tested_h5entity_path] = h5data

        response = server.get(f"/stats?file={filename}&path={tested_h5entity_path}")
        retrieved_stats = decode_response(response)
        assert retrieved_stats == expected_stats

    def test_paths(self, server):
        filename = "test.h5"

        with h5py.File(server.served_directory / filename, "w") as h5file:
            h5file["tree/branch/fruit"] = "apple"
            h5file["tree/branch/fruit_2"] = h5py.SoftLink("fruit")
            h5file["tree/other_branch"] = 5
            h5file["tree_2/branch"] = h5py.SoftLink("/tree/branch")
            h5file["tree_2/trunk"] = "birch"
            h5file["tree_3"] = h5py.ExternalLink("test2.h5", "/another_tree")

        response = server.get(f"/paths?file={filename}")
        retrieved_paths = decode_response(response)

        assert retrieved_paths == [
            "/",
            "/tree",
            "/tree/branch",
            "/tree/branch/fruit",
            "/tree/branch/fruit_2",
            "/tree/other_branch",
            "/tree_2",
            "/tree_2/branch",
            "/tree_2/trunk",
            "/tree_3",
        ]

        response = server.get(f"/paths?file={filename}&path=/tree/branch")
        retrieved_paths = decode_response(response)

        assert retrieved_paths == [
            "/tree/branch",
            "/tree/branch/fruit",
            "/tree/branch/fruit_2",
        ]

    @pytest.fixture
    def paths_file(self, server):
        path = server.served_directory / "paths.h5"
        with h5py.File(server.served_directory / "external.h5", "w") as h5file:
            h5file["target"] = [1, 2]
        with h5py.File(path, "w") as h5file:
            h5file["data"] = [3, 4]
            h5file["soft"] = h5py.SoftLink("/data")
            h5file["external"] = h5py.ExternalLink("external.h5", "/target")
        return path

    @pytest.mark.parametrize("resolve_links", tuple(LinkResolution))
    def test_paths_link_resolution(self, server, paths_file, resolve_links):
        url = f"/paths?{urlencode({'file': paths_file.name, 'resolve_links': resolve_links.value})}"
        assert decode_response(server.get(url)) == ["/", "/data", "/external", "/soft"]

    @pytest.mark.parametrize("resolve_links", tuple(LinkResolution))
    def test_paths_with_broken_soft_link(self, server, paths_file, resolve_links):
        with h5py.File(paths_file, "a") as h5file:
            h5file["broken"] = h5py.SoftLink("/missing")

        url = f"/paths?{urlencode({'file': paths_file.name, 'resolve_links': resolve_links.value})}"
        if resolve_links == LinkResolution.ALL:
            server.assert_error_code(url, 404)
        else:
            expected = ["/", "/broken", "/data", "/external", "/soft"]
            assert decode_response(server.get(url)) == expected

    @pytest.mark.parametrize("resolve_links", tuple(LinkResolution))
    def test_paths_with_broken_external_link(self, server, paths_file, resolve_links):
        with h5py.File(paths_file, "a") as h5file:
            h5file["broken"] = h5py.ExternalLink("missing.h5", "/target")

        url = f"/paths?{urlencode({'file': paths_file.name, 'resolve_links': resolve_links.value})}"
        if resolve_links == LinkResolution.ALL:
            server.assert_error_code(url, 404)
        else:
            expected = ["/", "/broken", "/data", "/external", "/soft"]
            assert decode_response(server.get(url)) == expected

    @pytest.mark.parametrize("endpoint", ("data", "stats"))
    @pytest.mark.parametrize("filter_mask", (0, 1))
    def test_unavailable_filter(self, server, endpoint, filter_mask):
        filename = "test.h5"
        data = np.arange(4, dtype="<i4")
        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            dataset = h5file.create_dataset(
                "filtered",
                shape=data.shape,
                dtype=data.dtype,
                chunks=data.shape,
                compression=65535,
                allow_unknown_filter=True,
            )
            dataset.id.write_direct_chunk((0,), data.tobytes(), filter_mask=filter_mask)

        # Metadata does not require the decoding plugin.
        server.get(f"/meta?file={filename}&path=/filtered")
        url = f"/{endpoint}?file={filename}&path=/filtered"
        if filter_mask == 0:
            server.assert_error_code(
                url,
                500,
                "Cannot read dataset. HDF5 filters unavailable for decoding: 65535. "
                "Check that the required filter plugins are installed.",
            )
        else:
            # Optional filters can be skipped for individual chunks.
            content = decode_response(server.get(url))
            if endpoint == "data":
                assert content == data.tolist()
            else:
                assert content["min"] == 0
                assert content["max"] == 3

    def test_404_on_non_existing_path(self, server):
        filename = "test.h5"
        not_a_path = "not_a_path"
        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            h5file["data"] = 0

        server.assert_error_code(f"/attr?file={filename}&path={not_a_path}", 404)
        server.assert_error_code(f"/data?file={filename}&path={not_a_path}", 404)
        server.assert_error_code(f"/meta?file={filename}&path={not_a_path}", 404)
        server.assert_error_code(f"/paths?file={filename}&path={not_a_path}", 404)
        server.assert_error_code(f"/stats?file={filename}&path={not_a_path}", 404)

    def test_404_on_non_existing_file(self, server):
        filename = "not_a_file.h5"
        path = "/"

        server.assert_error_code(f"/attr?file={filename}&path={path}", 404)
        server.assert_error_code(f"/data?file={filename}&path={path}", 404)
        server.assert_error_code(f"/meta?file={filename}&path={path}", 404)
        server.assert_error_code(f"/paths?file={filename}&path={path}", 404)
        server.assert_error_code(f"/stats?file={filename}&path={path}", 404)

    @pytest.mark.parametrize(
        "resolve_links",
        (LinkResolution.NONE, LinkResolution.ONLY_VALID, LinkResolution.ALL),
    )
    def test_meta_on_broken_soft_link(self, server, resolve_links):
        filename = "test.h5"
        link_path = "link"
        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            h5file[link_path] = h5py.SoftLink("not_an_entity")

        url = f"/meta?{urlencode({'file': filename, 'path': link_path, 'resolve_links': resolve_links.value})}"

        # It should return 404 if trying to resolve the broken link
        if resolve_links == LinkResolution.ALL:
            server.assert_error_code(url, 404)
        # It should return the link metadata when not resolving the link (resolve_links set to NONE or ONLY_VALID)
        else:
            response = server.get(url)
            content = decode_response(response)
            assert content == {
                "kind": "soft_link",
                "name": "link",
                "target_path": "not_an_entity",
            }

    def test_403_on_file_without_read_permission(self, server):
        filename = "test_permission.h5"
        path = "/"

        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            h5file["dset"] = 10

        os.chmod(
            server.served_directory / filename,
            mode=stat.S_IWUSR,
        )

        server.assert_error_code(f"/attr?file={filename}&path={path}", 403)
        server.assert_error_code(f"/data?file={filename}&path={path}", 403)
        server.assert_error_code(f"/meta?file={filename}&path={path}", 403)
        server.assert_error_code(f"/paths?file={filename}&path={path}", 403)
        server.assert_error_code(f"/stats?file={filename}&path={path}", 403)

    def test_422_on_dtype_safe_with_non_numeric_data(self, server):
        filename = "test.h5"
        path = "/data"

        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            h5file[path] = "I am not numeric"

        server.assert_error_code(f"/data?file={filename}&path={path}&dtype=safe", 422)

    @pytest.mark.parametrize(
        "format_arg",
        ("csv", "npy", "tiff"),
    )
    def test_422_on_format_incompatible_with_non_numeric_data(self, server, format_arg):
        filename = "test.h5"
        path = "/data"

        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            h5file[path] = "I am not numeric"

        server.assert_error_code(
            f"/data?file={filename}&path={path}&format={format_arg}", 422
        )

    def test_403_on_external_dataset(self, server):
        filename = "test.h5"
        external_filename = "external.bin"
        path = "/external"

        (server.served_directory / external_filename).write_bytes(
            np.arange(4, dtype="<i4").tobytes()
        )
        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            h5file.create_dataset(
                path,
                shape=(4,),
                dtype="<i4",
                external=[(str(server.served_directory / external_filename), 0, 16)],
            )

        server.assert_error_code(f"/data?file={filename}&path={path}", 403)
        server.assert_error_code(f"/stats?file={filename}&path={path}", 403)

    def test_422_on_invalid_query_arg(self, server):
        filename = "test.h5"
        path = "/data"

        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            h5file[path] = 500

        invalid_format = "foo"
        server.assert_error_code(
            f"/data?file={filename}&path={path}&format={invalid_format}",
            422,
        )

        invalid_link_resolution = "maybe"
        server.assert_error_code(
            f"/meta?file={filename}&path={path}&resolve_links={invalid_link_resolution}",
            422,
        )

    @pytest.mark.parametrize("format_arg", ("csv", "tiff"))
    def test_422_on_format_incompatible_with_empty_or_scalar_datasets(
        self, server, format_arg
    ):
        filename = "test.h5"

        with h5py.File(server.served_directory / filename, mode="w") as h5file:
            h5file["scalar"] = 55
            h5file["empty"] = h5py.Empty(dtype="<4f")

        server.assert_error_code(
            f"/data?file={filename}&path=/scalar&format={format_arg}", 422
        )
        server.assert_error_code(
            f"/data?file={filename}&path=/empty&format={format_arg}", 422
        )

    def test_serving_absolute_paths(self, server):
        filename = "test.h5"
        path = "/dset"
        absolute_path = (server.served_directory / filename).absolute()

        with h5py.File(absolute_path, mode="w") as h5file:
            h5file["dset"] = 10

        for endpoint in ["attr", "meta", "data", "stats"]:
            response = server.get(f"/{endpoint}?file={absolute_path}&path={path}")
            assert response.status == 200
