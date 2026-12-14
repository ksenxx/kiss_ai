# Author: Koushik Sen (ksen@berkeley.edu)
# Contributors:
# Koushik Sen (ksen@berkeley.edu)
# add your name here
"""Feishu/Lark Agent — channel agent with Feishu Open Platform tools.

Provides authenticated access to Feishu/Lark via app_id and app_secret.
Stores config in ``$KISS_HOME/third_party_agents/feishu/config.json``.

Usage::

    agent = FeishuAgent()
    agent.run(prompt_template="List all chats")
"""

from __future__ import annotations

import json
import sys
from typing import Any

from kiss.agents.seas.base.base_sea import ChannelSea
from kiss.agents.third_party_agents._channel_agent_utils import (
    BaseChannelAgent,
    ChannelConfig,
    ToolMethodBackend,
    channel_main,
    dump_bounded,
)
from kiss.core.browser_handoff import portal_handoff
from kiss.core.config import kiss_home

_FEISHU_DIR = kiss_home() / "third_party_agents" / "feishu"
_config = ChannelConfig(
    _FEISHU_DIR,
    (
        "app_id",
        "app_secret",
    ),
)


class FeishuSea(ChannelSea):
    """The ``/feishu`` SEA."""

    def description(self) -> str:
        """Return the one-sentence help text shown by ``/feishu help``."""
        return (
            "Channel agent for Feishu/Lark that authenticates with an app_id/app_secret and can "
            "list chats, get chat and user info, and list, send, reply to and delete messages; "
            'use run_agent(agent="feishu", task="...") or the `kiss-feishu -t \'<task>\'` CLI '
            "(start with the task `authenticate`)."
        )

    def tools(self, tools: list[Any]) -> list[Any]:
        """Return the Feishu/Lark channel tools (the SEA ``tools`` method).

        Called by the kiss-web daemon when this module's path is passed as
        the API's ``sea_path``: builds a fresh agent from the
        credentials persisted under ``$KISS_HOME`` and returns its
        authentication and backend tools.
        """
        return tools + FeishuAgent()._get_tools()


class FeishuChannelBackend(ToolMethodBackend):
    """Channel backend for Feishu/Lark Open Platform."""

    def __init__(self) -> None:
        self._client: Any = None
        self._connection_info: str = ""

    def connect(self) -> bool:
        """Authenticate with Feishu using stored app credentials."""
        cfg = _config.load()
        if not cfg:  # pragma: no branch
            self._connection_info = "No Feishu config found."
            return False
        try:
            import lark_oapi as lark

            self._client = (
                lark.Client.builder().app_id(cfg["app_id"]).app_secret(cfg["app_secret"]).build()
            )
            self._connection_info = f"Connected with app_id {cfg['app_id']}"
            return True
        except Exception as e:
            self._connection_info = f"Feishu connection failed: {e}"
            return False

    def _connected_client(self) -> Any:
        """Return the SDK client of the stored sign-in.

        Raises:
            RuntimeError: Feishu is not connected (never signed in, or the
                sign-in was cleared after the tools were handed out).
        """
        client = self._client  # read once: a clear between a check and a second read returns None
        if client is None:
            raise RuntimeError("Not connected to Feishu")
        return client

    def poll_messages(
        self, channel_id: str, oldest: str, limit: int = 10
    ) -> tuple[list[dict[str, Any]], str]:
        """Poll Feishu chat for new messages."""
        client = self._client
        if not client or not channel_id:  # pragma: no branch
            return [], oldest
        try:
            from lark_oapi.api.im.v1 import ListMessageRequest

            req = (
                ListMessageRequest.builder()
                .container_id(channel_id)
                .container_id_type("chat_id")
                .page_size(limit)
                .build()
            )
            resp = client.im.v1.message.list(req)
            if not resp.success():  # pragma: no branch
                return [], oldest
            messages: list[dict[str, Any]] = []
            new_oldest = oldest
            for item in resp.data.items or []:  # pragma: no branch
                ts = item.create_time or ""
                if oldest and ts <= oldest:  # pragma: no branch
                    continue
                new_oldest = ts
                body = item.body
                text = ""
                if body:  # pragma: no branch
                    try:
                        content = json.loads(body.content or "{}")
                        text = content.get("text", "")
                    except Exception:
                        text = str(body.content or "")
                messages.append(
                    {
                        "ts": ts,
                        "user": item.sender.id if item.sender else "",
                        "text": text,
                        "message_id": item.message_id or "",
                    }
                )
            return messages, new_oldest
        except Exception:
            return [], oldest

    def send_message(self, channel_id: str, text: str, thread_ts: str = "") -> None:
        """Send a Feishu message.

        Raises:
            RuntimeError: If not connected or the Feishu API reports a failure.
        """
        client = self._connected_client()
        from lark_oapi.api.im.v1 import CreateMessageRequest, CreateMessageRequestBody

        body = (
            CreateMessageRequestBody.builder()
            .receive_id(channel_id)
            .msg_type("text")
            .content(json.dumps({"text": text}))
            .build()
        )
        req = CreateMessageRequest.builder().receive_id_type("chat_id").request_body(body).build()
        resp = client.im.v1.message.create(req)
        if not resp.success():
            raise RuntimeError(resp.msg)

    def send_text_message(
        self, receive_id: str, text: str, receive_id_type: str = "chat_id"
    ) -> str:
        """Send a text message to a Feishu chat or user.

        Args:
            receive_id: Chat ID, user ID, or open ID depending on receive_id_type.
            text: Message text.
            receive_id_type: "chat_id", "user_id", "open_id", or "email".
                Default: "chat_id".

        Returns:
            JSON string with ok status and message id.
        """
        try:
            client = self._connected_client()
            from lark_oapi.api.im.v1 import CreateMessageRequest, CreateMessageRequestBody

            body = (
                CreateMessageRequestBody.builder()
                .receive_id(receive_id)
                .msg_type("text")
                .content(json.dumps({"text": text}))
                .build()
            )
            req = (
                CreateMessageRequest.builder()
                .receive_id_type(receive_id_type)
                .request_body(body)
                .build()
            )
            resp = client.im.v1.message.create(req)
            if not resp.success():  # pragma: no branch
                return json.dumps({"ok": False, "error": resp.msg})
            return json.dumps({"ok": True, "message_id": resp.data.message_id or ""})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def reply_message(self, message_id: str, text: str) -> str:
        """Reply to an existing Feishu message.

        Args:
            message_id: ID of the message to reply to.
            text: Reply text.

        Returns:
            JSON string with ok status and reply message id.
        """
        try:
            client = self._connected_client()
            from lark_oapi.api.im.v1 import ReplyMessageRequest, ReplyMessageRequestBody

            body = (
                ReplyMessageRequestBody.builder()
                .content(json.dumps({"text": text}))
                .msg_type("text")
                .build()
            )
            req = ReplyMessageRequest.builder().message_id(message_id).request_body(body).build()
            resp = client.im.v1.message.reply(req)
            if not resp.success():  # pragma: no branch
                return json.dumps({"ok": False, "error": resp.msg})
            return json.dumps({"ok": True, "message_id": resp.data.message_id or ""})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def delete_message(self, message_id: str) -> str:
        """Delete a Feishu message.

        Args:
            message_id: Message ID to delete.

        Returns:
            JSON string with ok status.
        """
        try:
            client = self._connected_client()
            from lark_oapi.api.im.v1 import DeleteMessageRequest

            req = DeleteMessageRequest.builder().message_id(message_id).build()
            resp = client.im.v1.message.delete(req)
            if not resp.success():  # pragma: no branch
                return json.dumps({"ok": False, "error": resp.msg})
            return json.dumps({"ok": True})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_messages(
        self,
        container_id: str,
        start_time: str = "",
        end_time: str = "",
        page_size: int = 20,
    ) -> str:
        """List messages in a Feishu chat.

        Args:
            container_id: Chat ID.
            start_time: Start Unix timestamp (seconds). Optional.
            end_time: End Unix timestamp (seconds). Optional.
            page_size: Maximum messages to return. Default: 20.

        Returns:
            JSON string with message list.
        """
        try:
            client = self._connected_client()
            from lark_oapi.api.im.v1 import ListMessageRequest

            builder = (
                ListMessageRequest.builder()
                .container_id(container_id)
                .container_id_type("chat_id")
                .page_size(page_size)
            )
            if start_time:  # pragma: no branch
                builder = builder.start_time(start_time)
            if end_time:  # pragma: no branch
                builder = builder.end_time(end_time)
            req = builder.build()
            resp = client.im.v1.message.list(req)
            if not resp.success():  # pragma: no branch
                return json.dumps({"ok": False, "error": resp.msg})
            messages = []
            for item in resp.data.items or []:  # pragma: no branch
                messages.append(
                    {
                        "message_id": item.message_id or "",
                        "msg_type": item.msg_type or "",
                        "create_time": item.create_time or "",
                        "sender_id": item.sender.id if item.sender else "",
                    }
                )
            return dump_bounded({"ok": True, "messages": messages})
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def list_chats(self, page_size: int = 20, page_token: str = "") -> str:
        """List Feishu chats the bot is a member of.

        Args:
            page_size: Maximum chats to return. Default: 20.
            page_token: Pagination token.

        Returns:
            JSON string with chat list (chat_id, name, description) and
            the ``page_token`` of the page that follows.  A page too
            long for one result comes cut, with ``"truncated": true``
            and without ``page_token``, which would skip the chats cut:
            ask for it again with a smaller ``page_size``.
        """
        try:
            client = self._connected_client()
            from lark_oapi.api.im.v1 import ListChatRequest

            req_builder = ListChatRequest.builder().page_size(page_size)
            if page_token:  # pragma: no branch
                req_builder = req_builder.page_token(page_token)
            resp = client.im.v1.chat.list(req_builder.build())
            if not resp.success():  # pragma: no branch
                return json.dumps({"ok": False, "error": resp.msg})
            chats = [
                {
                    "chat_id": c.chat_id or "",
                    "name": c.name or "",
                    "description": c.description or "",
                }
                for c in (resp.data.items or [])
            ]
            result: dict[str, Any] = {"ok": True, "chats": chats}
            if resp.data.page_token:  # pragma: no branch
                result["page_token"] = resp.data.page_token
            return dump_bounded(result)
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_chat(self, chat_id: str) -> str:
        """Get information about a Feishu chat.

        Args:
            chat_id: Chat ID.

        Returns:
            JSON string with chat details.
        """
        try:
            client = self._connected_client()
            from lark_oapi.api.im.v1 import GetChatRequest

            req = GetChatRequest.builder().chat_id(chat_id).build()
            resp = client.im.v1.chat.get(req)
            if not resp.success():  # pragma: no branch
                return json.dumps({"ok": False, "error": resp.msg})
            data = resp.data
            return json.dumps(
                {
                    "ok": True,
                    "chat_id": data.chat_id or "",
                    "name": data.name or "",
                    "description": data.description or "",
                    "owner_id": data.owner_id or "",
                },
                indent=2,
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})

    def get_user_info(self, user_id: str, user_id_type: str = "open_id") -> str:
        """Get Feishu user information.

        Args:
            user_id: User ID.
            user_id_type: ID type ("open_id", "user_id", "union_id"). Default: "open_id".

        Returns:
            JSON string with user info.
        """
        try:
            client = self._connected_client()
            from lark_oapi.api.contact.v3 import GetUserRequest

            req = GetUserRequest.builder().user_id(user_id).user_id_type(user_id_type).build()
            resp = client.contact.v3.user.get(req)
            if not resp.success():  # pragma: no branch
                return json.dumps({"ok": False, "error": resp.msg})
            user = resp.data.user
            return json.dumps(
                {
                    "ok": True,
                    "name": user.name or "" if user else "",
                    "email": user.email or "" if user else "",
                    "open_id": user.open_id or "" if user else "",
                }
            )
        except Exception as e:
            return json.dumps({"ok": False, "error": str(e)})


class FeishuAgent(BaseChannelAgent):
    """Channel agent with Feishu/Lark Open Platform tools."""

    def __init__(self) -> None:
        super().__init__("Feishu Agent")
        self._backend = FeishuChannelBackend()
        cfg = _config.load()
        if cfg:  # pragma: no branch
            try:
                import lark_oapi as lark

                self._backend._client = (
                    lark.Client.builder()
                    .app_id(cfg["app_id"])
                    .app_secret(cfg["app_secret"])
                    .build()
                )
            except Exception:
                pass

    def _is_authenticated(self) -> bool:
        """Return True if the backend is authenticated."""
        return self._backend._client is not None

    def _get_auth_tools(self) -> list:
        """Return channel-specific authentication tool functions."""
        agent = self

        def check_feishu_auth() -> str:
            """Check if Feishu credentials are configured and valid.

            Returns:
                Authentication status or instructions.
            """
            if agent._backend._client is None:  # pragma: no branch
                return (
                    "Not authenticated with Feishu/Lark. "
                    "Use authenticate_feishu(app_id=..., app_secret=...) to configure.\n"
                    "Get credentials from: https://open.feishu.cn/app (Feishu) "
                    "or https://open.larksuite.com/app (Lark international).\n"
                    "Create an app and find app_id and app_secret on the app's Credentials page."
                    + "\n"
                    + portal_handoff("https://open.feishu.cn/app")
                )
            try:
                resp = agent._backend.list_chats(page_size=1)
                data = json.loads(resp)
                if data.get("ok"):  # pragma: no branch
                    return json.dumps({"ok": True, "message": "Feishu authenticated."})
                return str(resp)
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def authenticate_feishu(app_id: str, app_secret: str) -> str:
            """Store and validate Feishu app credentials.

            Args:
                app_id: Feishu app ID from developer console.
                app_secret: Feishu app secret from developer console.

            Returns:
                Validation result or error message.
            """
            for val, name in [(app_id, "app_id"), (app_secret, "app_secret")]:  # pragma: no branch
                if not val.strip():  # pragma: no branch
                    return f"{name} cannot be empty."
            try:
                import lark_oapi as lark

                client = (
                    lark.Client.builder()
                    .app_id(app_id.strip())
                    .app_secret(app_secret.strip())
                    .build()
                )
                agent._backend._client = client
                _config.save({"app_id": app_id.strip(), "app_secret": app_secret.strip()})
                return json.dumps({"ok": True, "message": "Feishu credentials saved."})
            except Exception as e:
                return json.dumps({"ok": False, "error": str(e)})

        def clear_feishu_auth() -> str:
            """Clear the stored Feishu credentials.

            Returns:
                Status message.
            """
            _config.clear()
            agent._backend._client = None
            return "Feishu authentication cleared."

        return [check_feishu_auth, authenticate_feishu, clear_feishu_auth]


def _make_backend() -> FeishuChannelBackend:
    """Create a configured backend for channel poll mode."""
    backend = FeishuChannelBackend()
    cfg = _config.load()
    if not cfg:  # pragma: no branch
        print("Not authenticated. Run: kiss-feishu -t 'authenticate'")
        sys.exit(1)
    import lark_oapi as lark

    backend._client = (
        lark.Client.builder().app_id(cfg["app_id"]).app_secret(cfg["app_secret"]).build()
    )
    return backend


def main() -> None:
    """Run the FeishuAgent from the command line with chat persistence."""
    channel_main(
        FeishuAgent,
        "kiss-feishu",
        channel_name="Feishu",
        make_backend=_make_backend,
    )


if __name__ == "__main__":
    main()
