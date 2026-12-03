"""Title storage over the host's persistence layer, with a legacy fallback.

Hermes replaced the concrete ``hermes_state.SessionDB`` with a deprecation
stand-in (``_SessionDB``) that carries only the methods the plugin guide lists.
The title surface disappeared with it: ``set_auto_title``, ``get_session_title``,
``get_session_title_source``, ``set_session_title_source`` and the
``TITLE_SOURCE_*`` constants are no longer on the class, so every background
evaluation raised ``AttributeError: type object '_SessionDB' has no attribute
'TITLE_SOURCE_USER'`` and no title was ever written again.

Titles now live in ``persistence.sessions`` — ``open_persistence(profile_scope())``
— whose ``TitleSource`` enum is the same derived < llm < user authority model
under new names (``.value`` carries the strings the store persists).

``TitleStore`` keeps the old surface on top of whichever store the host has:
persistence first, the legacy methods of an older ``SessionDB`` second. It also
carries the ``TITLE_SOURCE_*`` / ``MAX_TITLE_LENGTH`` constants so call sites can
keep comparing plain strings against what ``get_session_title_source`` returns.
Anything that did not move (``get_messages_as_conversation``,
``list_sessions_rich``, ``close``) is forwarded to the legacy handle unchanged.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)

# 宿主的 provenance 常量：字符串形态与 persistence.TitleSource.value 一致
TITLE_SOURCE_DERIVED = "derived"
TITLE_SOURCE_LLM = "llm"
TITLE_SOURCE_USER = "user"

# persistence.conversation.sessions.MAX_TITLE_LENGTH 的镜像；老宿主 / 测试 fake
# 没有该属性时仍要能用，数值跟随宿主（100）。
MAX_TITLE_LENGTH = 100

# profile home -> 打开的 persistence 句柄（含双重检查锁）。按 home 缓存，避免
# 模块级单例把首个 profile 的 store 泄露给后续 profile。
_stores: Dict[str, Any] = {}
_stores_lock = threading.Lock()
_store_warned = False


def _legacy_session_db() -> Any:
    """The host's ``SessionDB``, whatever it currently is (full class or stand-in)."""
    from hermes_state import SessionDB as _SessionDB

    return _SessionDB()


def _home_key() -> Optional[str]:
    try:
        from hermes_state import get_hermes_home

        return str(get_hermes_home())
    except Exception:
        return None


def _open_store(home: Optional[str]) -> Any:
    """This profile's persistence handle, or None when the host has none."""
    global _store_warned
    if home is None:
        return None
    cached = _stores.get(home)
    if cached is not None:
        return cached
    with _stores_lock:
        cached = _stores.get(home)
        if cached is not None:
            return cached
        try:
            from persistence_assembly import open_persistence, profile_scope

            store = open_persistence(profile_scope(home=Path(home)))
        except Exception as exc:  # pragma: no cover - only on pre-persistence hosts
            if not _store_warned:
                _store_warned = True
                log.info(
                    "auto-titler: host persistence unavailable (%s); using legacy SessionDB title API",
                    type(exc).__name__,
                )
            return None
        _stores[home] = store
        return store


def _title_source(value: Any) -> Any:
    """``str``/``TitleSource`` -> the host's ``TitleSource``; the raw value when the host has none."""
    try:
        from persistence.conversation.sessions import TitleSource
    except Exception:  # pragma: no cover - persistence is always present when a store opened
        return getattr(value, "value", value)

    if isinstance(value, TitleSource):
        return value
    return TitleSource(str(getattr(value, "value", value)))


class TitleStore:
    """Legacy ``SessionDB`` title surface backed by ``persistence.sessions``."""

    TITLE_SOURCE_DERIVED = TITLE_SOURCE_DERIVED
    TITLE_SOURCE_LLM = TITLE_SOURCE_LLM
    TITLE_SOURCE_USER = TITLE_SOURCE_USER
    MAX_TITLE_LENGTH = MAX_TITLE_LENGTH

    def __init__(
        self, db: Any = None, home: Optional[str] = None, persistence: Any = None
    ) -> None:
        self._db = db if db is not None else _legacy_session_db()
        self._home = home if home is not None else _home_key()
        # 显式注入 persistence（测试用）时不再走 profile 解析
        self._persistence: Any = persistence
        self._opened = persistence is not None

    # -- 句柄 ----------------------------------------------------------------

    @property
    def persistence(self) -> Any:
        """Persistence handle for this profile, or None when the host has none."""
        if not self._opened:
            self._persistence = _open_store(self._home)
            self._opened = True
        return self._persistence

    @property
    def legacy(self) -> Any:
        """The underlying host ``SessionDB`` (messages, listings, close)."""
        return self._db

    # -- 标题读取 ------------------------------------------------------------

    def get_session_title(self, session_id: str) -> Optional[str]:
        store = self.persistence
        if store is not None:
            title = store.sessions.get_title(session_id)
            return None if title is None else str(title)
        fn = getattr(self._db, "get_session_title", None)
        res = fn(session_id) if callable(fn) else None
        return None if res is None else str(res)

    def get_session_title_source(self, session_id: str) -> Optional[str]:
        """Provenance as a plain string (``derived`` / ``llm`` / ``user``)."""
        store = self.persistence
        if store is not None:
            source = store.sessions.get_title_source(session_id)
            value = getattr(source, "value", source)
            return None if value is None else str(value)
        fn = getattr(self._db, "get_session_title_source", None)
        res = fn(session_id) if callable(fn) else None
        return None if res is None else str(res)

    # -- 标题写入 ------------------------------------------------------------

    def set_auto_title(self, session_id: str, title: str, *, source: str) -> bool:
        """Write at ``derived``/``llm`` authority; False when a higher one holds the row."""
        store = self.persistence
        if store is not None:
            return bool(
                store.sessions.set_auto_title(session_id, title, source=_title_source(source))
            )
        fn = getattr(self._db, "set_auto_title", None)
        if callable(fn):
            return bool(fn(session_id, title, source=source))
        legacy = getattr(self._db, "set_session_title", None)
        return bool(legacy(session_id, title)) if callable(legacy) else False

    def set_session_title(self, session_id: str, title: str) -> bool:
        """Write at ``user`` authority (only the fail-closed legacy recovery path calls this)."""
        store = self.persistence
        if store is not None:
            return bool(store.sessions.set_title(session_id, title))
        fn = getattr(self._db, "set_session_title", None)
        return bool(fn(session_id, title)) if callable(fn) else False

    def set_session_title_source(self, session_id: str, source: str) -> bool:
        store = self.persistence
        if store is not None:
            return bool(store.sessions.set_title_source(session_id, _title_source(source)))
        fn = getattr(self._db, "set_session_title_source", None)
        return bool(fn(session_id, source)) if callable(fn) else False

    def cas_llm_title(self, session_id: str, title: str, expected: Optional[str]) -> bool:
        """``llm -> llm`` rename: refuse when the row moved off ``expected``/``llm``.

        ``set_auto_title`` only accepts a strictly higher authority, so an equal
        ``llm`` write is refused by design — the rename therefore runs as one
        ``UPDATE`` inside the host's single-writer transaction, exactly like the
        legacy ``SessionDB._execute_write`` path. The compare guards both a manual
        ``/title`` and another automatic writer landing mid-call.
        """
        if self.get_session_title_source(session_id) != TITLE_SOURCE_LLM:
            return False
        if expected is not None and self.get_session_title(session_id) != expected:
            return False

        def _update(conn: Any) -> bool:
            return (
                conn.execute(
                    "UPDATE sessions SET title = ?, title_source = ? "
                    "WHERE id = ? AND title IS ? AND title_source = ?",
                    (title, TITLE_SOURCE_LLM, session_id, expected, TITLE_SOURCE_LLM),
                ).rowcount
                > 0
            )

        store = self.persistence
        if store is not None:
            holder = getattr(getattr(store.sessions, "_store", None), "holder", None)
            exec_write = getattr(holder() if callable(holder) else None, "_execute_write", None)
            if callable(exec_write):
                return bool(exec_write(_update))
            return False

        exec_write = getattr(self._db, "_execute_write", None)
        if callable(exec_write):
            return bool(exec_write(_update))
        return False

    # -- 用量记账 ------------------------------------------------------------

    def record_auxiliary_usage(
        self,
        session_id: str,
        task: str,
        *,
        model: Optional[str] = None,
        billing_provider: Optional[str] = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        estimated_cost_usd: Optional[float] = None,
    ) -> None:
        """Dashboard accounting; a host without either API is silently skipped."""
        store = self.persistence
        if store is not None:
            rec = getattr(getattr(store, "usage", None), "record_auxiliary_usage", None)
            if not callable(rec):
                return
            from persistence.conversation.usage import TokenCounts

            rec(
                session_id,
                task,
                model=model,
                billing_provider=billing_provider,
                tokens=TokenCounts(
                    input_tokens=int(input_tokens or 0),
                    output_tokens=int(output_tokens or 0),
                    cache_read_tokens=int(cache_read_tokens or 0),
                    cache_write_tokens=int(cache_write_tokens or 0),
                ),
                estimated_cost_usd=estimated_cost_usd,
            )
            return
        rec = getattr(self._db, "record_auxiliary_usage", None)
        if callable(rec):
            rec(
                session_id,
                task,
                model=model,
                billing_provider=billing_provider,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read_tokens=cache_read_tokens,
                cache_write_tokens=cache_write_tokens,
                estimated_cost_usd=estimated_cost_usd,
            )

    # -- 其余接口转发给宿主句柄 ------------------------------------------------

    def close(self) -> None:
        for handle in (self._persistence, self._db):
            closer = getattr(handle, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:
                    pass

    def __getattr__(self, name: str) -> Any:
        # 只对未定义的属性生效：get_messages_as_conversation / list_sessions_rich /
        # resolve_session_id / _execute_write 等仍由宿主 SessionDB 提供。
        legacy = object.__getattribute__(self, "_db")
        return getattr(legacy, name)