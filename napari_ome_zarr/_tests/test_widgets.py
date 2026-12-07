from napari_ome_zarr.widgets import connect

import tempfile
from pathlib import Path

import zarr
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication

from napari_ome_zarr.widgets.tree import ZarrTree, _LOADING

def test_connection_is_cached_and_rewrites_to_s3_url(monkeypatch):
    """
    Testing the login form. Specifically, it checks that the connection is cached and
    that S3 URLs are parsed into zarr storage options correctly.
    """
    calls = []

    # sentinel object to be returned by the patched open_group function
    sentinel = object()

    # create a fake form object to be returned by the patched open_group function
    monkeypatch.setattr(
        connect.zarr,
        "open_group",
        lambda *args, **kwargs: calls.append((args, kwargs)) or sentinel,
    )

    form = connect.ConnectionForm()
    form.url.value = "https://radosgw.example.org/bucket/image.ome.zarr"
    form.access_key.value = "access"
    form.secret_key.value = "secret"

    assert form.connect() is sentinel
    assert calls == [
        (
            ("s3://bucket/image.ome.zarr",),
            {
                "mode": "r",
                "storage_options": {
                    "key": "access",
                    "secret": "secret",
                    "client_kwargs": {"endpoint_url": "https://radosgw.example.org"},
                },
            },
        )
    ]

    form.secret_key.value = "new-secret"
    assert form._tested_group is None


def test_tree_lazy_loads_children_on_expand(tmpdir):
    """
    Test traversal with a basic image + labels group
    """
    from ome_zarr.data import coins
    QApplication.instance() or QApplication([])

    image, labels = coins()
    image.labels = {"labels": labels}

    path = tmpdir / "image_coins.ome.zarr"
    image.to_ome_zarr(str(path))

    group = zarr.open_group(str(path), mode="r")

    tree = ZarrTree()
    tree.set_group(group)

    # Get the root item of the tree and check that it has a single child representing the top-level group
    root_item = tree.topLevelItem(0)
    assert root_item.childCount() == 1
    assert root_item.child(0).text(0) == _LOADING  # not yet expanded

    # Expand the root item to trigger lazy loading of its children
    tree._on_expanded(root_item)
    names = sorted(root_item.child(i).text(0) for i in range(root_item.childCount()))
    assert " labels (Group)" in names
    assert "🧊 s0 ((203, 284), uint8)" in names
    assert "🧊 s1 ((101, 142), uint8)" in names
    assert "🧊 s2 ((50, 71), uint8)" in names
    assert "🧊 s3 ((25, 35), uint8)" in names
    assert "🧊 s4 ((12, 17), uint8)" in names

    # traverse into labels group
    sub_item = next(
        root_item.child(i)
        for i in range(root_item.childCount())
        if root_item.child(i).text(0).endswith("labels (Group)")
    )
    assert sub_item.child(0).text(0) == _LOADING

    tree._on_expanded(sub_item)
    assert sub_item.child(0).text(0).startswith("🏷️")

    leaf_item = sub_item.child(0)
    sub_item.treeWidget().clearSelection()
    leaf_item.setSelected(True)
    assert leaf_item.data(0, Qt.ItemDataRole.UserRole) is not None
