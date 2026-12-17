# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Tests for resolving gateway-backed MCP clients after they were closed."""

import json
import tempfile
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from agentscope.mcp import HttpMCPConfig, MCPClient
from agentscope.tool import LocalBackend
from agentscope.workspace import DockerWorkspace, LocalWorkspace
from agentscope.workspace._gateway_client import GatewayClient


class TestSandboxedMCPReconnect(IsolatedAsyncioTestCase):
    """A closed gateway proxy is re-registered instead of handed out."""

    def _make_workspace(
        self,
    ) -> tuple[DockerWorkspace, set[tuple[str, str, str]]]:
        """Bind a sandboxed workspace to a simulated gateway registry."""
        # pylint: disable-next=consider-using-with
        directory = self.enterContext(tempfile.TemporaryDirectory())
        workspace = DockerWorkspace(host_workdir=directory)
        workspace.workdir = directory
        workspace._backend = LocalBackend()
        gateway = GatewayClient(workspace._backend, 5600)
        registered: set[tuple[str, str, str]] = set()

        async def request(
            method: str,
            path: str,
            *,
            params: dict[str, str],
            body: dict[str, Any] | None = None,
        ) -> tuple[int, bytes]:
            agent_id = params["agent_id"]
            session_id = params["session_id"]
            if method == "POST":
                assert body is not None
                key = (agent_id, session_id, body["name"])
                if key in registered:
                    return 409, b'{"detail":"already exists"}'
                registered.add(key)
                return 200, b'{"ok":true}'
            self.assertEqual(method, "DELETE")
            name = path.removeprefix("/mcps/").partition("/registrations/")[0]
            key = (agent_id, session_id, name)
            if key not in registered:
                detail = (
                    f"{name!r} not found for agent={agent_id!r} "
                    f"session={session_id!r}"
                )
                return 404, json.dumps({"detail": detail}).encode("utf-8")
            registered.remove(key)
            return 200, b'{"ok":true}'

        gateway.exec_request = AsyncMock(side_effect=request)
        workspace._gateway = gateway
        return workspace, registered

    @staticmethod
    def _spec(stateful: bool) -> MCPClient:
        """Return a configuration usable by either gateway client mode."""
        return MCPClient(
            name="demo",
            is_stateful=stateful,
            mcp_config=HttpMCPConfig(url="http://example.test/mcp"),
        )

    async def _assert_relisted(self, stateful: bool) -> None:
        workspace, registered = self._make_workspace()
        scope = {"agent_id": "agent", "session_id": "session"}
        proxy = await workspace.add_mcp(self._spec(stateful), **scope)
        self.assertTrue(proxy.is_connected)

        await proxy.close(ignore_errors=False)
        self.assertFalse(proxy.is_connected)
        self.assertEqual(registered, set())

        (relisted,) = await workspace.list_mcps(**scope)
        self.assertIs(relisted, proxy)
        self.assertTrue(relisted.is_connected)
        self.assertEqual(registered, {("agent", "session", "demo")})

    async def test_list_mcps_reconnects_a_closed_stateless_proxy(self) -> None:
        """A stateless gateway proxy still needs its registration."""
        await self._assert_relisted(False)

    async def test_list_mcps_reconnects_a_closed_stateful_proxy(self) -> None:
        """A stateful gateway proxy re-registers after close."""
        await self._assert_relisted(True)

    async def _assert_lookup_rejects_closed(self, stateful: bool) -> None:
        workspace, _ = self._make_workspace()
        scope = {"agent_id": "agent", "session_id": "session"}
        proxy = await workspace.add_mcp(self._spec(stateful), **scope)
        await proxy.close(ignore_errors=False)

        with self.assertRaisesRegex(
            RuntimeError,
            "not loaded in this session",
        ):
            await workspace.get_mcp_client(
                "demo",
                **scope,
                connect_if_missing=False,
            )

        (relisted,) = await workspace.list_mcps(**scope)
        self.assertIs(
            await workspace.get_mcp_client(
                "demo",
                **scope,
                connect_if_missing=False,
            ),
            relisted,
        )

    async def test_lookup_without_connect_rejects_closed_stateless_proxy(
        self,
    ) -> None:
        """A closed stateless proxy is not a loaded client."""
        await self._assert_lookup_rejects_closed(False)

    async def test_lookup_without_connect_rejects_closed_stateful_proxy(
        self,
    ) -> None:
        """A closed stateful proxy is not a loaded client."""
        await self._assert_lookup_rejects_closed(True)

    async def test_local_stateless_client_needs_no_connection(self) -> None:
        """A local stateless client stays usable without a connection."""
        with tempfile.TemporaryDirectory() as workdir:
            workspace = LocalWorkspace(workdir=workdir)
            client = self._spec(False)
            added = await workspace.add_mcp(client)
            self.assertFalse(added.is_connected)
            self.assertEqual(await workspace.list_mcps(), [added])
            self.assertIs(
                await workspace.get_mcp_client(
                    "demo",
                    connect_if_missing=False,
                ),
                added,
            )
