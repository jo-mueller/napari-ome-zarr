"""Store connection form: URL/credentials entry, test, and caching."""

from __future__ import annotations

import zarr
from magicgui.widgets import Container, LineEdit, Password, PushButton
from napari.utils.notifications import show_error
from psygnal import Signal
from urllib.parse import urlsplit

from ..ome_zarr_reader import Multiscales, Plate


class ConnectionForm(Container):
    """Widget for entering a store URL and optional S3 credentials.

    Emits `opened` with the `zarr.Group` when "Open" succeeds. A successful
    connection is cached in memory and reused until the URL or keys change.
    """

    opened = Signal(object)  # zarr.Group
    status_changed = Signal(str)

    def __init__(self):
        super().__init__()
        self._tested_group: zarr.Group | None = None

        self.url = LineEdit(label="URL/Path")
        self.access_key = LineEdit(label="Access key (optional)")
        self.secret_key = Password(label="Secret key (optional)")
        for field in (self.url, self.access_key):
            field.changed.connect(self._clear_connection_cache)

        test_button = PushButton(text="Test connection")
        open_button = PushButton(text="Connect")
        test_button.clicked.connect(self._on_test_clicked)
        open_button.clicked.connect(self._on_open_clicked)

        self.append(self.url)
        self.append(self.access_key)
        self.append(self.secret_key)
        self.append(Container(widgets=[test_button, open_button], layout="horizontal"))

    def _clear_connection_cache(self) -> None:
        """Drop the in-memory connection after the URL or access key change."""
        self._tested_group = None

    def connect(self) -> zarr.Group:
        """
        Return the cached group, or open the current form values.

        The secret key is cleared from the form after a successful connection,
        so an empty secret reuses the cached group.
        """
        url = self.url.value.strip()
        access_key = self.access_key.value.strip()
        secret_key = self.secret_key.value
        if not url:
            raise ValueError("Enter a URL or path.")
        if self._tested_group is not None and not secret_key:
            return self._tested_group
        if bool(access_key) != bool(secret_key):
            raise ValueError("Provide both access and secret keys, or leave both empty.")

        # Parse the URL and extract the S3 bucket and key path.
        # S3 stores need to be passed as s3:// to zarr.open_group,
        # otherwise zarr will not recognize it as an S3 store.

        if url.startswith(("http://", "https://")):
            u = urlsplit(url)
            bucket, _, key_path = u.path.strip("/").partition("/")

            storage_options = {
                "anon": not access_key,
                "client_kwargs": {"endpoint_url": f"{u.scheme}://{u.netloc}"},
            }
            if access_key:
                storage_options.update({"key": access_key, "secret": secret_key})

            url = f"s3://{bucket}/{key_path}"
            
        elif url.startswith("s3://"):
            u = urlsplit(url)
            url = f"s3://{u.netloc}/{u.path.strip('/')}"
            storage_options = (
                {"key": access_key, "secret": secret_key}
                if access_key
                else {"anon": True}
            )
        else:
            storage_options = None
        self.status_changed.emit("Connecting...")
        group = zarr.open_group(
            url,
            mode="r",
            storage_options=storage_options,
            )
        # ponytail: fsspec still holds the secret inside the store; this only clears the UI copy
        self.secret_key.value = ""
        self._tested_group = group
        return group

    def _on_test_clicked(self) -> None:
        """Test the entered store without loading its layers."""
        try:
            _ = self.connect()
            msg = f"Connection test succeeded for {self.url.value.strip()}"
        except Exception as e:
            msg = f"Connection test for {self.url.value.strip()} failed with {type(e).__name__}: {e}"
        self.status_changed.emit(msg)

    def _on_open_clicked(self) -> None:
        try:
            group = self.connect()
        except Exception as e:
            msg = f"Failed to open with {type(e).__name__}: {e}"
            self.status_changed.emit(msg)
            return
        self.opened.emit(group)
