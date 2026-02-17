"""StreamWrapper for PokemonRedExperiments shared map visualization.

Sends player coordinates to the shared visualization server over WebSocket.
Adapted from KantoRL stream_wrapper.py (pattern only).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import gymnasium as gym

from porygon.memory.addresses import Addr
from porygon.memory.reader import read_byte


class StreamWrapper(gym.Wrapper):
    """Sends agent position to shared map visualization server.

    Connects to the PokemonRedExperiments WebSocket server to show
    this agent's progress on the shared Kanto map.

    Does not modify observations, rewards, or info. Read-only wrapper.
    """

    def __init__(
        self,
        env: gym.Env,
        username: str = "Porygon",
        url: str = "wss://transdimensional.xyz/broadcast",
        color: str = "#ff6600",
        upload_interval: int = 500,
    ) -> None:
        super().__init__(env)
        self._username = username
        self._url = url
        self._color = color
        self._upload_interval = upload_interval
        self._step_counter = 0
        self._coord_history: list[list[int]] = []
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ws = None

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_counter += 1

        # Read position directly from emulator
        if hasattr(self.env, "pyboy"):
            pyboy = self.env.pyboy
            x = read_byte(pyboy, Addr.PLAYER_X)
            y = read_byte(pyboy, Addr.PLAYER_Y)
            map_id = read_byte(pyboy, Addr.MAP_ID)
            self._coord_history.append([x, y, map_id])

        # Upload periodically
        if self._step_counter % self._upload_interval == 0 and self._coord_history:
            self._send_coords()
            self._coord_history.clear()

        return obs, reward, terminated, truncated, info

    def _send_coords(self) -> None:
        """Send coordinates to visualization server."""
        try:
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
            self._loop.run_until_complete(self._async_send())
        except Exception:
            pass  # Never crash training

    async def _async_send(self) -> None:
        """Async WebSocket send."""
        try:
            import websockets
            if self._ws is None:
                self._ws = await websockets.connect(self._url)

            message = json.dumps({
                "metadata": {
                    "user": self._username,
                    "color": self._color,
                    "env_id": 0,
                    "sprite_id": 137,  # Porygon sprite ID
                },
                "coords": self._coord_history,
            })
            await self._ws.send(message)
        except Exception:
            self._ws = None  # Reset connection on failure

    def close(self) -> None:
        if self._ws is not None:
            try:
                if self._loop:
                    self._loop.run_until_complete(self._ws.close())
            except Exception:
                pass
        super().close()
