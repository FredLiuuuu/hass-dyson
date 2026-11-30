"""Tests for fetching new AWS IoT credentials when a cloud reconnect fails.

Dyson's AWS IoT token expires after some days and the cloud closes each
connection after 24 hours. A reconnect that keeps using the token fetched at
setup fails for good once the token has expired, leaving the device
unavailable until the config entry is reloaded.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from custom_components.hass_dyson.const import CONF_SERIAL_NUMBER
from custom_components.hass_dyson.coordinator import DysonDataUpdateCoordinator
from custom_components.hass_dyson.device import DysonDevice

OLD_CRED = json.dumps({"client_id": "c", "token_value": "old", "token_signature": "s"})
NEW_CRED = json.dumps({"client_id": "c", "token_value": "new", "token_signature": "s"})


@pytest.fixture
def mock_hass():
    """Mock Home Assistant instance."""
    hass = MagicMock()
    hass.async_add_executor_job = AsyncMock()
    return hass


def _cloud_device(mock_hass, connection_type="cloud_only"):
    return DysonDevice(
        hass=mock_hass,
        serial_number="RB05-CLOUD",
        host="robot.local",
        credential="",
        connection_type=connection_type,
        cloud_host="iot.example",
        cloud_credential=OLD_CRED,
    )


class TestDeviceCloudCredentialRefresh:
    """Device side: refresh after a failed reconnect."""

    @pytest.mark.asyncio
    async def test_failed_reconnect_fetches_new_token_and_retries(self, mock_hass):
        device = _cloud_device(mock_hass)
        device.connect = AsyncMock(side_effect=[False, True])
        refresher = AsyncMock(return_value=("iot.example", NEW_CRED))
        device.set_cloud_credential_refresher(refresher)

        with patch("asyncio.sleep", new=AsyncMock()) as sleep:
            await device._reconnect_after_disconnect()

        refresher.assert_awaited_once()
        assert device.connect.await_count == 2
        assert device.cloud_credential == NEW_CRED
        # Retried at once: only the initial settle sleep, no backoff wait.
        assert sleep.await_count == 1

    @pytest.mark.asyncio
    async def test_new_endpoint_is_stored(self, mock_hass):
        device = _cloud_device(mock_hass)
        device.set_cloud_credential_refresher(
            AsyncMock(return_value=("iot2.example", NEW_CRED))
        )

        assert await device._async_refresh_cloud_credentials() is True
        assert device.cloud_host == "iot2.example"
        assert device.cloud_credential == NEW_CRED

    @pytest.mark.asyncio
    async def test_unchanged_token_does_not_retry_at_once(self, mock_hass):
        device = _cloud_device(mock_hass)
        device.connect = AsyncMock(side_effect=[False, True])
        device.set_cloud_credential_refresher(
            AsyncMock(return_value=("iot.example", OLD_CRED))
        )

        with patch("asyncio.sleep", new=AsyncMock()) as sleep:
            await device._reconnect_after_disconnect()

        # Second connect came from the normal loop, after a backoff wait.
        assert device.connect.await_count == 2
        assert sleep.await_count == 2
        assert device.cloud_credential == OLD_CRED

    @pytest.mark.asyncio
    async def test_refresher_error_keeps_retry_loop_running(self, mock_hass):
        device = _cloud_device(mock_hass)
        device.connect = AsyncMock(side_effect=[False, True])
        device.set_cloud_credential_refresher(
            AsyncMock(side_effect=RuntimeError("Dyson API down"))
        )

        with patch("asyncio.sleep", new=AsyncMock()):
            await device._reconnect_after_disconnect()

        assert device.connect.await_count == 2
        assert device.cloud_credential == OLD_CRED

    @pytest.mark.asyncio
    async def test_empty_api_answer_keeps_current_token(self, mock_hass):
        device = _cloud_device(mock_hass)
        device.set_cloud_credential_refresher(AsyncMock(return_value=(None, None)))

        assert await device._async_refresh_cloud_credentials() is False
        assert device.cloud_host == "iot.example"
        assert device.cloud_credential == OLD_CRED

    @pytest.mark.asyncio
    async def test_refresh_is_rate_limited(self, mock_hass):
        device = _cloud_device(mock_hass)
        refresher = AsyncMock(return_value=("iot.example", OLD_CRED))
        device.set_cloud_credential_refresher(refresher)

        await device._async_refresh_cloud_credentials()
        await device._async_refresh_cloud_credentials()
        assert refresher.await_count == 1

        device._last_cloud_credential_refresh -= (
            device._cloud_credential_refresh_interval + 1
        )
        await device._async_refresh_cloud_credentials()
        assert refresher.await_count == 2

    @pytest.mark.asyncio
    async def test_local_only_never_fetches_cloud_token(self, mock_hass):
        device = _cloud_device(mock_hass, connection_type="local_only")
        refresher = AsyncMock(return_value=("iot.example", NEW_CRED))
        device.set_cloud_credential_refresher(refresher)

        assert await device._async_refresh_cloud_credentials() is False
        refresher.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_without_refresher_behaviour_is_unchanged(self, mock_hass):
        device = _cloud_device(mock_hass)
        device.connect = AsyncMock(side_effect=[False, True])

        with patch("asyncio.sleep", new=AsyncMock()) as sleep:
            await device._reconnect_after_disconnect()

        assert device.connect.await_count == 2
        assert sleep.await_count == 2
        assert device.cloud_credential == OLD_CRED


def _coordinator():
    with patch(
        "custom_components.hass_dyson.coordinator.DataUpdateCoordinator.__init__"
    ):
        coordinator = DysonDataUpdateCoordinator.__new__(DysonDataUpdateCoordinator)
    coordinator.hass = MagicMock()
    entry = MagicMock()
    entry.data = {CONF_SERIAL_NUMBER: "RB05-CLOUD"}
    coordinator.config_entry = entry
    coordinator._device_capabilities = []
    coordinator._device_category = ["robot"]
    coordinator._firmware_version = "Unknown"
    coordinator.device = None
    return coordinator


def _iot_credentials(token="tok"):
    creds = {
        "client_id": "c",
        "custom_authorizer_name": "auth",
        "token_key": "token",
        "token_value": token,
        "token_signature": "s",
    }
    return {"cloud_host": "iot.example", "cloud_credentials": creds}


class TestCoordinatorCloudCredentialRefresh:
    """Coordinator side: register and serve the refresher."""

    def test_build_cloud_credential_data(self):
        data = DysonDataUpdateCoordinator._build_cloud_credential_data(
            _iot_credentials()
        )
        assert json.loads(data)["token_value"] == "tok"

    @pytest.mark.parametrize(
        "cloud_credentials",
        [
            {"cloud_host": None, "cloud_credentials": {}},
            {"cloud_host": "iot.example", "cloud_credentials": {}},
            {
                "cloud_host": "iot.example",
                "cloud_credentials": {"client_id": "c", "token_value": "t"},
            },
        ],
    )
    def test_build_cloud_credential_data_incomplete(self, cloud_credentials):
        assert (
            DysonDataUpdateCoordinator._build_cloud_credential_data(cloud_credentials)
            is None
        )

    @pytest.mark.asyncio
    async def test_fetch_returns_new_credentials_and_closes_client(self):
        coordinator = _coordinator()
        client = MagicMock()
        client.close = AsyncMock()
        with (
            patch.object(
                coordinator,
                "_authenticate_cloud_client",
                AsyncMock(return_value=client),
            ),
            patch.object(
                coordinator,
                "_extract_cloud_credentials",
                AsyncMock(return_value=_iot_credentials("fresh")),
            ),
        ):
            host, data = await coordinator._async_fetch_cloud_credential_data()

        assert host == "iot.example"
        assert json.loads(data)["token_value"] == "fresh"
        client.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_fetch_closes_client_on_error(self):
        coordinator = _coordinator()
        client = MagicMock()
        client.close = AsyncMock()
        with (
            patch.object(
                coordinator,
                "_authenticate_cloud_client",
                AsyncMock(return_value=client),
            ),
            patch.object(
                coordinator,
                "_extract_cloud_credentials",
                AsyncMock(side_effect=RuntimeError("boom")),
            ),
            pytest.raises(RuntimeError),
        ):
            await coordinator._async_fetch_cloud_credential_data()

        client.close.assert_awaited_once()

    async def _create(self, coordinator, cloud_credentials, mqtt_password="pw"):
        device = MagicMock()
        device.connect = AsyncMock(return_value=True)
        with (
            patch(
                "custom_components.hass_dyson.coordinator.ha_instance_id.async_get",
                AsyncMock(return_value="uuid"),
            ),
            patch(
                "custom_components.hass_dyson.device.DysonDevice",
                return_value=device,
            ),
            patch.object(
                coordinator, "_refine_capabilities_from_device_state", AsyncMock()
            ),
            patch.object(coordinator, "_get_device_host", return_value="1.2.3.4"),
            patch.object(coordinator, "_get_mqtt_prefix", return_value="276"),
        ):
            await coordinator._create_cloud_device(
                device_info=MagicMock(),
                mqtt_credentials={"mqtt_password": mqtt_password},
                cloud_credentials=cloud_credentials,
            )
        return device

    @pytest.mark.asyncio
    async def test_cloud_device_gets_refresher(self):
        coordinator = _coordinator()
        device = await self._create(coordinator, _iot_credentials(), mqtt_password="")

        device.set_cloud_credential_refresher.assert_called_once_with(
            coordinator._async_fetch_cloud_credential_data
        )

    @pytest.mark.asyncio
    async def test_device_without_cloud_credentials_gets_no_refresher(self):
        coordinator = _coordinator()
        device = await self._create(
            coordinator, {"cloud_host": None, "cloud_credentials": {}}
        )

        device.set_cloud_credential_refresher.assert_not_called()
