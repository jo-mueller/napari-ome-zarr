"""Store connection form: URL/credentials entry, test, and caching."""

from __future__ import annotations

import zarr
from magicgui.widgets import Container, LineEdit, Password, PushButton, ComboBox
from napari.utils.notifications import show_error
from psygnal import Signal
from urllib.parse import urlsplit
from superqt import QCollapsible
from botocore.session import Session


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

        # Config fields for S3 and AWS profile authentication
        self.access_key = LineEdit(label="Access key", visible=False)
        self.secret_key = Password(label="Secret key", visible=False)
        self.endpoint_url = LineEdit(label="Endpoint URL", visible=False)
        self.region = ComboBox(
            label="Region",
            choices=["", *Session().get_available_regions("s3")],
            visible=False,
        )

        # AWS profile selection to be populated dynamically
        self.profile = ComboBox(label="Profile (optional)", choices=[], visible=False)

        # Fields that should trigger clearing the connection cache when changed
        for field in (self.url, self.access_key, self.secret_key, self.endpoint_url, self.region):
            field.changed.connect(self._clear_connection_cache)
        self.profile.changed.connect(self._clear_connection_cache)

        # Buttons to test and open the connection
        test_button = PushButton(text="Test connection")
        open_button = PushButton(text="Connect")
        test_button.clicked.connect(self._on_test_clicked)
        open_button.clicked.connect(self._on_open_clicked)
        self.test_open_buttons = Container(widgets=[test_button, open_button], layout="horizontal")

        # Advanced settings for the connection
        self._connection_config = QCollapsible(
            "Connection Options",
        )
        self._connection_config.setToolTip(
            "Advanced connection options for the remote store"
            )

        self._connect_mode = ComboBox(
            label="Connection mode", choices=["http(s)", "s3", "AWS profile"],
            )
        self._connect_mode.changed.connect(self._on_auth_method_changed)

        # Add widgets to the layout, http(s) is default
        self.append(self.url)
        self._connection_config.addWidget(self._connect_mode.native)
        self._connection_config.addWidget(
            Container(widgets=[
                self.access_key,
                self.secret_key,
                self.endpoint_url,
                self.region
                ]
            ).native
        )
        self._connection_config.addWidget(
            Container(widgets=[self.profile]).native)
        self.native.layout().addWidget(self._connection_config)
        self.native.layout().addWidget(self.test_open_buttons.native)

    def _on_auth_method_changed(self) -> None:
        """
        What fields to show if a different auth method is chosen.
        """
        mode = self._connect_mode.value
        if mode == "http(s)":
            self.access_key.visible = False
            self.secret_key.visible = False
            self.endpoint_url.visible = False
            self.region.visible = False
            self.profile.visible = False
        elif mode == "s3":
            self.access_key.visible = True
            self.secret_key.visible = True
            self.endpoint_url.visible = True
            self.region.visible = True
            self.profile.visible = False
        elif mode == "AWS profile":
            self.access_key.visible = False
            self.secret_key.visible = False
            self.endpoint_url.visible = False
            self.region.visible = False
            self.profile.visible = True

            # find available AWS profiles
            self.profile.choices = Session().available_profiles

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

        mode = self._connect_mode.value
        if mode == "s3" and bool(access_key) != bool(secret_key):
            raise ValueError("Provide both access and secret keys, or leave both empty.")
        if mode == "AWS profile" and not self.profile.value:
            raise ValueError("Select an AWS profile.")

        # Parse the URL and extract the S3 bucket and key path.
        # S3 stores need to be passed as s3:// to zarr.open_group,
        # otherwise zarr will not recognize it as an S3 store.

        client_kwargs = {}
        endpoint_url = self.endpoint_url.value.strip()
        region = self.region.value

        if url.startswith(("http://", "https://")):
            u = urlsplit(url)
            bucket, _, key_path = u.path.strip("/").partition("/")
            url = f"s3://{bucket}/{key_path}"
            if mode != "s3" or not endpoint_url:
                endpoint_url = f"{u.scheme}://{u.netloc}"

        elif url.startswith("s3://"):
            u = urlsplit(url)
            url = f"s3://{u.netloc}/{u.path.strip('/')}"
        else:
            storage_options = None

        if url.startswith("s3://"):
            if endpoint_url:
                client_kwargs["endpoint_url"] = endpoint_url
            if region and mode == "s3":
                client_kwargs["region_name"] = region

            if mode == "http(s)":
                storage_options = {"anon": True}
            elif mode == "s3":
                storage_options = {"key": access_key, "secret": secret_key, "anon": False}
            else:
                storage_options = {"profile": self.profile.value, "anon": False}

            if client_kwargs:
                storage_options["client_kwargs"] = client_kwargs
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
