"""Full-screen interactive terminal UI for ``optics live``.

Built on Textual's full-screen :class:`~textual.app.App` (alternate screen
buffer, redrawn in place). A persistent input box, parameter hint, and status
bar sit at the bottom; executed actions accumulate in a scrollable history
pane above that auto-scrolls to the newest entry.
"""

from __future__ import annotations

import asyncio
import functools
import os
import threading
from dataclasses import dataclass
from typing import Any, Callable

from rich.text import Text
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from optics_framework.helper.live import (
    ActionResult,
    ActionStatus,
    LiveController,
    NLRunStatus,
    NLStep,
    NLStepKind,
    NLSummary,
    SaveConflictError,
)


_STATUS_HINT = "/help · /quit · Tab complete · Ctrl-K keywords · Ctrl-N AI mode"
_BUSY_MESSAGE = "Busy — wait for the current action to finish."
_EMPTY_HISTORY_TEXT = "  No actions yet. Type a keyword and press Enter, or /help."
_POPUP_SCROLL_HINT = "↑/↓ PgUp/PgDn scroll · Esc close"

_STATUS_STYLE_MAP: dict[ActionStatus, tuple[str, str]] = {
    ActionStatus.PASS: ("#00cc66", "✓"),
    ActionStatus.FAIL: ("#ff5555", "✗"),
    ActionStatus.WARN: ("#ffaa00", "!"),
    ActionStatus.RUNNING: ("#ffcc00", "⋯"),
    ActionStatus.INFO: ("#55ccff", "•"),
}

_HELP_TEXT = """\
Optics Live — command reference

  Type a keyword call and press Enter to run it against the target, e.g.
      launch_app
      press_element ${login_btn} index=0
      enter_text ${username} "hello world"

  The target (appium/selenium/playwright/…) comes from the project's config.yaml.
  Recording is always on — every successful action is buffered. Use /save to persist.

Natural-language mode (Ctrl-N)
  Toggle AI mode and type an instruction in plain English, e.g.
      type "movies for kids" in the search bar
      click the home button
  An LLM reads the screen and drives keywords step-by-step until the goal is reached.
  Each executed keyword is recorded (so a successful run is /save-able). Ctrl-X aborts.
  Requires an enabled 'llm_models' entry (gemini, openai or anthropic) in config.yaml.

Slash commands (work in both modes)
  /save <test_case> <module_name>
                 Save recorded actions as <module_name> in modules/modules.csv and a
                 <test_case> row in test_cases/test_cases.csv (appends if they exist;
                 clears the buffer so the next actions form the next module)
  /device [id]   List/switch connected Android + iOS devices (Appium sessions only)
  /elements      Show named elements and their locators (read-only)
  /screenshot    Capture the device screen to a file
  /help          Show this reference
  /quit          End the session (driver teardown) and exit

Keys
  Enter          Run the command / accept the highlighted completion
  Tab / S-Tab    Cycle completions
  Up / Down      Recall command history (or scroll an open popup)
  ${             Suggest element names
  Ctrl-K         Toggle the keyword browser (Up/Down to move, Enter to pick)
  Ctrl-N         Toggle natural-language (AI) mode
  Ctrl-X         Abort a running AI run (stops at the next step)
  Esc            Close any popup, completions, or the keyword browser
  Ctrl-C / Ctrl-D
                 Quit

Press Esc to close this help."""


@dataclass(frozen=True)
class CompletionItem:
    """Single completion candidate shown in the inline completion dropdown."""

    label: str
    insert_text: str
    replace_len: int
    meta: str = ""


def compute_completions(
    before_cursor: str, controller: Any, nl_mode: bool
) -> list[CompletionItem]:
    """Compute keyword or ``${element}`` completions for ``before_cursor``."""
    if nl_mode:
        return []
    marker = before_cursor.rfind("${")
    if marker != -1 and "}" not in before_cursor[marker:]:
        prefix = before_cursor[marker + 2 :]
        return _element_completions(prefix, controller)
    return _keyword_completions(before_cursor, controller)


def _element_completions(prefix: str, controller: Any) -> list[CompletionItem]:
    names_fn = getattr(controller, "element_names", None)
    if names_fn is None:
        return []
    locator_fn = getattr(controller, "element_first_locator", lambda _n: None)
    items: list[CompletionItem] = []
    lowered = prefix.lower()
    for name in names_fn():
        if name.lower().startswith(lowered):
            locator = locator_fn(name) or ""
            items.append(
                CompletionItem(
                    label=name,
                    insert_text=f"{name}}}",
                    replace_len=len(prefix),
                    meta=locator[:60] if locator else "",
                )
            )
    return items


def _keyword_completions(before: str, controller: Any) -> list[CompletionItem]:
    if before.startswith("/"):
        return []
    parts = before.split()
    typing_first = len(parts) == 0 or (len(parts) == 1 and not before.endswith(" "))
    if not typing_first:
        return []
    names_fn = getattr(controller, "keyword_names", None)
    if names_fn is None:
        return []
    sig_fn = getattr(controller, "keyword_signature", lambda _k: None)
    word = parts[0] if parts else ""
    lowered = word.lower()
    items: list[CompletionItem] = []
    for keyword in names_fn():
        if keyword.startswith(lowered):
            items.append(
                CompletionItem(
                    label=keyword,
                    insert_text=keyword,
                    replace_len=len(word),
                    meta=sig_fn(keyword) or "",
                )
            )
    return items


def compute_ghost_hint(text: str, controller: Any, nl_mode: bool) -> str:
    """Return remaining keyword signature tokens for the typed keyword."""
    if not text or text.startswith("/") or nl_mode:
        return ""
    parts = text.split()
    if not parts:
        return ""
    sig_fn = getattr(controller, "keyword_signature", None)
    if sig_fn is None:
        return ""
    signature = sig_fn(parts[0].lower())
    if not signature:
        return ""
    hint_tokens = signature.split(" ")[1:]
    remaining = hint_tokens[len(parts) - 1 :]
    return " ".join(remaining)


def format_entry_text(result: ActionResult) -> Text:
    """Render an :class:`ActionResult` as styled Rich text for the history pane."""
    if result.nl_thinking:
        return Text(f"     thinking: {result.raw}", style="#777777 italic")

    style, icon = _STATUS_STYLE_MAP.get(result.status, ("#55ccff", "•"))
    icon_lead = "   " if result.nl_child else " "
    detail_lead = "       " if result.nl_child else "     "

    out = Text()
    out.append(f" {icon_lead}{icon} ", style=style)
    out.append(result.raw, style="bold")
    out.append("\n")

    if result.status == ActionStatus.RUNNING:
        out.append(f"{detail_lead}running…", style="#ffcc00")
        return out
    if result.status == ActionStatus.INFO:
        if result.message:
            out.append(f"{detail_lead}{result.message}", style="#999999")
        return out

    detail = f"{detail_lead}{result.elapsed:.2f}s"
    if result.status == ActionStatus.PASS and result.strategy:
        detail += f"  [{result.strategy}]"
    out.append(detail, style="#999999")
    if result.message:
        msg_style = {
            ActionStatus.FAIL: "#ff5555",
            ActionStatus.WARN: "#ffaa00",
        }.get(result.status, "#999999")
        out.append(f"  {result.message}", style=msg_style)
    return out


def format_nl_summary(summary: NLSummary) -> str:
    """Build the single-line summary suffix for a completed natural-language run."""
    labels = {
        NLRunStatus.PASS: "done",
        NLRunStatus.UNVERIFIED: "PASS (unverified)",
        NLRunStatus.ABORTED: "aborted",
        NLRunStatus.MAX_STEPS: "stopped (max steps)",
    }
    label = labels.get(summary.status, "failed")
    parts = [f"{label} · {summary.steps} step(s) · {summary.elapsed:.1f}s"]
    if summary.status in (NLRunStatus.PASS, NLRunStatus.UNVERIFIED) and summary.steps:
        parts.append(f"recorded {summary.steps} (/save to keep)")
    if summary.message and summary.status != NLRunStatus.PASS:
        parts.append(summary.message)
    return " · ".join(parts)


def format_elements_text(controller: Any) -> str:
    """Build the read-only element list shown by ``/elements``."""
    names_fn = getattr(controller, "element_names", None)
    names = names_fn() if names_fn else []
    if not names:
        return " No named elements found in this project. "
    locator_fn = getattr(controller, "element_first_locator", lambda _n: None)
    lines = ["Named elements (read-only):", ""]
    for name in names:
        lines.append(f"  {name}")
        locator = locator_fn(name) or ""
        if locator:
            lines.append(f"      → {locator}")
    lines.extend(["", "Press Esc to close."])
    return "\n".join(lines)


class SelectionModal(ModalScreen[str | None]):
    """Modal picker for keywords (Ctrl-K) and connected devices (/device)."""

    BINDINGS = [
        Binding("escape", "dismiss_modal", "Close", show=False),
    ]

    def __init__(self, title: str, items: list[tuple[str, str]]):
        super().__init__()
        self._title = title
        self._items = items

    def compose(self) -> ComposeResult:
        options = (
            [Option(label, id=str(i)) for i, (label, _val) in enumerate(self._items)]
            if self._items
            else [Option("(none)", disabled=True)]
        )
        yield Vertical(
            Static(self._title, classes="modal-title", markup=False),
            OptionList(*options, id="selection-list"),
            classes="modal-dialog selection-dialog",
        )

    def on_mount(self) -> None:
        self._apply_height_caps()
        self.query_one("#selection-list", OptionList).focus()

    def on_resize(self) -> None:
        self._apply_height_caps()

    def _apply_height_caps(self) -> None:
        height = self.app.size.height or 24
        self.query_one(".selection-dialog").styles.max_height = max(6, height)
        self.query_one("#selection-list", OptionList).styles.max_height = min(
            18, max(2, height - 5)
        )

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if not self._items:
            self.dismiss(None)
            return
        idx = event.option_index
        if 0 <= idx < len(self._items):
            self.dismiss(self._items[idx][1])

    def action_dismiss_modal(self) -> None:
        self.dismiss(None)


class TextPopupModal(ModalScreen[None]):
    """Scrollable read-only popup for ``/help`` and ``/elements``."""

    BINDINGS = [
        Binding("escape", "dismiss_modal", "Close", show=False),
        Binding("up", "scroll_line(-1)", "Up", show=False),
        Binding("down", "scroll_line(1)", "Down", show=False),
        Binding("pageup", "scroll_page(-1)", "Page Up", show=False),
        Binding("pagedown", "scroll_page(1)", "Page Down", show=False),
    ]

    def __init__(self, title: str, text: str):
        super().__init__()
        self._title = title
        self._text = text

    def compose(self) -> ComposeResult:
        yield Vertical(
            Static(self._title, classes="modal-title", markup=False),
            VerticalScroll(
                Static(self._text, id="popup-text", markup=False),
                id="popup-scroll",
            ),
            Static(_POPUP_SCROLL_HINT, id="popup-hint", markup=False),
            classes="modal-dialog popup-dialog",
        )

    def on_mount(self) -> None:
        self._apply_height_caps()
        self.query_one("#popup-scroll", VerticalScroll).focus()
        self.call_after_refresh(self._update_scroll_hint)

    def on_resize(self) -> None:
        self._apply_height_caps()
        self.call_after_refresh(self._update_scroll_hint)

    def _apply_height_caps(self) -> None:
        height = self.app.size.height or 24
        self.query_one(".popup-dialog").styles.max_height = min(34, max(7, height))
        self.query_one("#popup-scroll", VerticalScroll).styles.max_height = min(
            28, max(2, height - 6)
        )

    def _update_scroll_hint(self) -> None:
        scroll = self.query_one("#popup-scroll", VerticalScroll)
        hint = self.query_one("#popup-hint", Static)
        hint.display = scroll.max_scroll_y > 0

    def action_scroll_line(self, delta: int) -> None:
        scroll = self.query_one("#popup-scroll", VerticalScroll)
        scroll.scroll_relative(y=delta, animate=False)

    def action_scroll_page(self, direction: int) -> None:
        scroll = self.query_one("#popup-scroll", VerticalScroll)
        page = max(1, scroll.size.height - 1)
        scroll.scroll_relative(y=direction * page, animate=False)

    def action_dismiss_modal(self) -> None:
        self.dismiss(None)


class LiveInput(Input):
    """Single-line input with completion cycling, history recall, and live shortcuts."""

    def __init__(self, tui: LiveTUI, **kwargs: Any):
        super().__init__(select_on_focus=False, **kwargs)
        self._tui = tui

    async def on_key(self, event: events.Key) -> None:
        handled = self._dispatch_key(event.key)
        if handled:
            event.stop()
            event.prevent_default()

    def _dispatch_key(self, key: str) -> bool:
        if key == "tab":
            self._tui.cycle_completion(1)
            return True
        if key == "shift+tab":
            self._tui.cycle_completion(-1)
            return True
        if key == "escape":
            return self._tui.hide_completions()
        if key in ("up", "down"):
            self._tui.recall_history(backward=(key == "up"))
            return True
        if key == "enter" and self._tui.apply_highlighted_completion():
            return True
        return self._dispatch_shortcut(key)

    def _dispatch_shortcut(self, key: str) -> bool:
        if key == "ctrl+k":
            self._tui.action_keyword_browser()
            return True
        if key == "ctrl+n":
            self._tui.action_toggle_nl()
            return True
        if key == "ctrl+x" and self._tui._nl_running:
            self._tui.action_abort_nl()
            return True
        if key in ("ctrl+c", "ctrl+d"):
            self._tui.action_request_quit()
            return True
        return False


class LiveTUI(App[None]):
    """Wires :class:`LiveController` to a full-screen Textual application."""

    TITLE = "Optics Live"

    CSS = """
    Screen {
        layout: vertical;
        background: $background;
    }
    #history {
        height: 1fr;
        padding: 0 1;
        scrollbar-gutter: stable;
    }
    .history-entry {
        width: 1fr;
    }
    #empty-history {
        color: #999999;
        width: 1fr;
    }
    #completions {
        display: none;
        max-height: 12;
        width: auto;
        min-width: 32;
        max-width: 80;
        border: round #5588cc;
        background: $surface;
        margin: 0 1;
    }
    #input-box {
        height: auto;
        border-top: solid #444444;
        border-bottom: solid #444444;
        padding: 0 1;
    }
    #input-row {
        height: 1;
    }
    #input-prefix {
        width: auto;
        height: 1;
        color: #ffffff;
        text-style: bold;
    }
    #input-prefix.ai-mode {
        color: #ffcc00;
    }
    #command-input {
        width: 1fr;
        height: 1;
        border: none;
        padding: 0;
        background: transparent;
    }
    #command-input:focus {
        border: none;
    }
    #signature-hint {
        display: none;
        height: 1;
        color: #777777;
        text-style: italic;
        padding: 0 0 0 2;
    }
    #status-bar {
        height: 1;
        padding: 0 1;
        color: #888888;
    }
    SelectionModal, TextPopupModal {
        align: center middle;
    }
    .modal-dialog {
        background: $surface;
        border: round #5588cc;
        padding: 0 1;
    }
    .selection-dialog {
        width: 56;
        max-width: 90%;
        height: auto;
        max-height: 22;
    }
    .popup-dialog {
        width: 76;
        max-width: 92%;
        height: auto;
        max-height: 34;
    }
    .modal-title {
        text-style: bold;
        padding: 0 0 1 0;
    }
    #selection-list {
        height: auto;
        max-height: 18;
        border: none;
    }
    #popup-scroll {
        height: auto;
        max-height: 28;
    }
    #popup-text {
        width: 1fr;
    }
    #popup-hint {
        color: #999999;
        height: 1;
    }
    """

    BINDINGS = [
        Binding("ctrl+c", "request_quit", "Quit", show=False, priority=True),
        Binding("ctrl+d", "request_quit", "Quit", show=False, priority=True),
        Binding("ctrl+k", "keyword_browser", "Keywords", show=False),
        Binding("ctrl+n", "toggle_nl", "AI Mode", show=False),
        Binding("ctrl+x", "abort_nl", "Abort AI", show=False),
        Binding("pageup", "scroll_history(-1)", "Scroll Up", show=False),
        Binding("pagedown", "scroll_history(1)", "Scroll Down", show=False),
    ]

    def __init__(self, controller: LiveController):
        super().__init__()
        self.controller = controller
        self.entries: list[ActionResult] = []
        self._entry_widgets: dict[int, Static] = {}
        self._busy = False
        self._quit_armed = False
        self._save_armed: tuple[str, str] | None = None
        self._known_devices: list[str] = []

        self._nl_mode = False
        self._nl_running = False
        self._nl_abort = False

        self._history: list[str] = []
        self._history_index: int | None = None
        self._history_draft = ""
        self._completion_items: list[CompletionItem] = []
        self._suppress_completion_refresh = False
        self._thread_id = threading.get_ident()

    def compose(self) -> ComposeResult:
        yield VerticalScroll(
            Static(_EMPTY_HISTORY_TEXT, id="empty-history", markup=False),
            id="history",
        )
        yield OptionList(id="completions")
        with Vertical(id="input-box"):
            with Horizontal(id="input-row"):
                yield Static("› ", id="input-prefix", markup=False)
                yield LiveInput(self, id="command-input")
            yield Static("", id="signature-hint", markup=False)
        yield Static(self._render_status_text(), id="status-bar", markup=False)

    def on_mount(self) -> None:
        self._thread_id = threading.get_ident()
        self.query_one("#history", VerticalScroll).can_focus = False
        self.query_one("#completions", OptionList).can_focus = False
        self._focus_input()
        self._update_status_bar()
        log_path = getattr(self.controller, "live_log_path", None)
        if log_path:
            self._info(f"Session log: {log_path}")
        if hasattr(self.controller, "run_keyword"):
            self._run_keyword_async("launch_app")
        supports_hotplug = getattr(self.controller, "supports_adb_hotplug", None)
        if supports_hotplug is not None and supports_hotplug():
            self._start_device_monitor()

    # -- Thread-safe UI helpers -------------------------------------------------

    def _post_ui(self, fn: Callable[..., Any], *args: Any) -> None:
        if threading.get_ident() == self._thread_id:
            fn(*args)
        elif self.is_running:
            try:
                self.call_from_thread(fn, *args)
            except RuntimeError:
                pass

    def _focus_input(self) -> None:
        if not self.is_mounted:
            return
        self.query_one("#command-input", LiveInput).focus()

    # -- History pane -----------------------------------------------------------

    def _append_entry(self, result: ActionResult) -> None:
        self.entries.append(result)
        if not self.is_mounted:
            return
        empty = self.query_one("#empty-history", Static)
        empty.display = False
        widget = Static(format_entry_text(result), classes="history-entry", markup=False)
        self._entry_widgets[id(result)] = widget
        history = self.query_one("#history", VerticalScroll)
        history.mount(widget)
        history.scroll_end(animate=False)

    def _refresh_entry(self, result: ActionResult) -> None:
        if not self.is_mounted:
            return
        widget = self._entry_widgets.get(id(result))
        if widget is not None:
            widget.update(format_entry_text(result))
        self.query_one("#history", VerticalScroll).scroll_end(animate=False)

    def _info(self, message: str, raw: str = "") -> None:
        self._append_entry(
            ActionResult(
                raw=raw or message,
                status=ActionStatus.INFO,
                message=message if raw else None,
            )
        )

    # -- Status bar & prompt ----------------------------------------------------

    def _render_status_text(self) -> Text:
        target_fn = getattr(self.controller, "active_target", None)
        device = target_fn() if target_fn else ""
        if self._nl_mode:
            mode_style, mode_label = ("#ffcc00", "AI …" if self._nl_running else "AI ●")
        else:
            mode_style, mode_label = ("#ff5555 bold", "rec ●")
        out = Text()
        out.append(device, style="#cccccc bold")
        out.append("  ·  ", style="#444444")
        out.append(mode_label, style=mode_style)
        out.append("  ·  ", style="#444444")
        out.append(_STATUS_HINT, style="#888888")
        return out

    def _update_status_bar(self) -> None:
        if not self.is_mounted:
            return
        self.query_one("#status-bar", Static).update(self._render_status_text())
        prefix = self.query_one("#input-prefix", Static)
        prefix.update("ai › " if self._nl_mode else "› ")
        prefix.set_class(self._nl_mode, "ai-mode")

    def _update_signature_hint(self, text: str) -> None:
        if not self.is_mounted:
            return
        hint_text = compute_ghost_hint(text, self.controller, self._nl_mode)
        hint = self.query_one("#signature-hint", Static)
        hint.update(hint_text)
        hint.display = bool(hint_text)

    # -- Input events, completions & history ------------------------------------

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id != "command-input":
            return
        self._update_signature_hint(event.value)
        if self._suppress_completion_refresh:
            self._suppress_completion_refresh = False
            return
        before = event.value[: event.input.cursor_position]
        self._refresh_completions(before, select_first=False)

    def _set_input_value(
        self, inp: LiveInput, value: str, cursor_position: int | None = None
    ) -> None:
        if inp.value != value:
            self._suppress_completion_refresh = True
            inp.value = value
        if cursor_position is not None:
            inp.cursor_position = cursor_position

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "command-input":
            return
        self.hide_completions()
        text = event.value
        if text.strip() and (not self._history or self._history[-1] != text):
            self._history.append(text)
        self._history_index = None
        self._history_draft = ""
        self._set_input_value(event.input, "")
        self._update_signature_hint("")
        self._submit(text)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option_list.id != "completions":
            return
        self._apply_completion_at(event.option_index)
        self._focus_input()

    def _refresh_completions(self, before_cursor: str, select_first: bool) -> None:
        items = compute_completions(before_cursor, self.controller, self._nl_mode)
        self._completion_items = items
        if not self.is_mounted:
            return
        menu = self.query_one("#completions", OptionList)
        menu.clear_options()
        if not items:
            menu.display = False
            return
        options = [
            Option(f"{item.label}  {item.meta}" if item.meta else item.label)
            for item in items
        ]
        menu.add_options(options)
        menu.highlighted = 0 if select_first else None
        menu.display = True

    def hide_completions(self) -> bool:
        if not self.is_mounted:
            return False
        menu = self.query_one("#completions", OptionList)
        was_open = menu.display
        menu.display = False
        menu.clear_options()
        self._completion_items = []
        return was_open

    def cycle_completion(self, delta: int) -> None:
        if not self.is_mounted:
            return
        inp = self.query_one("#command-input", LiveInput)
        menu = self.query_one("#completions", OptionList)
        if not menu.display:
            before = inp.value[: inp.cursor_position]
            self._refresh_completions(before, select_first=False)
            return
        count = len(self._completion_items)
        if count == 0:
            return
        current = menu.highlighted
        if current is None:
            menu.highlighted = 0 if delta >= 0 else count - 1
        else:
            menu.highlighted = (current + delta) % count

    def apply_highlighted_completion(self) -> bool:
        if not self.is_mounted:
            return False
        menu = self.query_one("#completions", OptionList)
        if not menu.display or menu.highlighted is None:
            return False
        return self._apply_completion_at(menu.highlighted)

    def _apply_completion_at(self, index: int) -> bool:
        if not (0 <= index < len(self._completion_items)):
            return False
        item = self._completion_items[index]
        inp = self.query_one("#command-input", LiveInput)
        pos = inp.cursor_position
        before = inp.value[:pos]
        after = inp.value[pos:]
        start = max(0, pos - item.replace_len)
        new_before = before[:start] + item.insert_text
        self._set_input_value(inp, new_before + after, cursor_position=len(new_before))
        self.hide_completions()
        self._update_signature_hint(inp.value)
        return True

    def recall_history(self, backward: bool) -> None:
        self.hide_completions()
        if not self._history:
            return
        inp = self.query_one("#command-input", LiveInput)
        if backward:
            if self._history_index is None:
                self._history_draft = inp.value
                self._history_index = len(self._history) - 1
            elif self._history_index > 0:
                self._history_index -= 1
            value = self._history[self._history_index]
        else:
            if self._history_index is None:
                return
            if self._history_index < len(self._history) - 1:
                self._history_index += 1
                value = self._history[self._history_index]
            else:
                self._history_index = None
                value = self._history_draft
        self._set_input_value(inp, value, cursor_position=len(value))
        self._update_signature_hint(value)

    # -- Overlays / Modals ------------------------------------------------------

    def open_overlay(
        self, title: str, items: list[tuple[str, str]], on_select: Callable[[str], None]
    ) -> None:
        if len(self.screen_stack) > 1:
            return
        self.hide_completions()

        def _done(choice: str | None) -> None:
            if choice is not None:
                on_select(choice)
            self._focus_input()

        self.push_screen(SelectionModal(title, items), _done)

    def open_popup(self, title: str, text: str) -> None:
        if len(self.screen_stack) > 1:
            return
        self.hide_completions()
        self.push_screen(TextPopupModal(title, text), lambda _res: self._focus_input())

    # -- Actions & key shortcuts ------------------------------------------------

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action == "abort_nl":
            return self._nl_running
        if action in ("keyword_browser", "toggle_nl", "scroll_history"):
            return len(self.screen_stack) == 1
        return True

    def action_scroll_history(self, direction: int) -> None:
        if not self.is_mounted or len(self.screen_stack) > 1:
            return
        history = self.query_one("#history", VerticalScroll)
        page = max(1, history.size.height - 1)
        history.scroll_relative(y=direction * page, animate=False)

    def action_keyword_browser(self) -> None:
        if len(self.screen_stack) > 1:
            return
        names_fn = getattr(self.controller, "keyword_names", None)
        names = names_fn() if names_fn else []
        items = [(kw, kw) for kw in names]
        self.open_overlay("Keywords (Enter to pick)", items, self._pick_keyword)

    def _pick_keyword(self, keyword: str) -> None:
        if not self.is_mounted:
            return
        inp = self.query_one("#command-input", LiveInput)
        text = f"{keyword} "
        self._set_input_value(inp, text, cursor_position=len(text))
        self._update_signature_hint(text)

    def action_toggle_nl(self) -> None:
        if len(self.screen_stack) > 1:
            return
        self._toggle_nl_mode()

    def action_abort_nl(self) -> None:
        self._abort_nl()

    def action_request_quit(self) -> None:
        self._request_quit()

    # -- Command handling -------------------------------------------------------

    def _submit(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        if self._busy:
            self._info(_BUSY_MESSAGE)
            return
        lowered = text.lower()
        is_quit = lowered in ("/quit", "/exit", "quit", "exit") or lowered.startswith(("/quit ", "/exit "))
        if not is_quit:
            self._quit_armed = False
        if text.startswith("/"):
            self._handle_command(text)
        elif lowered in ("quit", "exit"):
            self._handle_command("/quit")
        elif self._nl_mode:
            self._run_nl_async(text)
        else:
            self._run_keyword_async(text)

    def _run_keyword_async(self, text: str) -> None:
        pending = ActionResult(raw=text, status=ActionStatus.RUNNING)
        self._append_entry(pending)
        self._busy = True
        self._execute_keyword_worker(text, pending)

    @work(exclusive=False)
    async def _execute_keyword_worker(self, text: str, pending: ActionResult) -> None:
        try:
            result = await asyncio.to_thread(self.controller.run_keyword, text)
            pending.status = result.status
            pending.keyword = result.keyword
            pending.params = result.params
            pending.elapsed = result.elapsed
            pending.strategy = result.strategy
            pending.message = result.message
        except Exception as exc:  # noqa: BLE001 - never crash the UI
            pending.status = ActionStatus.FAIL
            pending.message = f"{type(exc).__name__}: {exc}"
        finally:
            self._busy = False
            self._refresh_entry(pending)
            self._update_status_bar()

    # -- Natural-language mode --------------------------------------------------

    def _toggle_nl_mode(self) -> None:
        if self._nl_running:
            self._info("Can't switch modes while a natural-language run is active (Ctrl-X to abort).")
            return
        self._nl_mode = not self._nl_mode
        self.hide_completions()
        self._update_status_bar()
        if self.is_mounted:
            self._update_signature_hint(self.query_one("#command-input", LiveInput).value)
        if self._nl_mode:
            self._info("Natural-language mode ON — describe an action in English. Ctrl-N to exit.")
            nl_avail = getattr(self.controller, "natural_language_available", None)
            if nl_avail is not None and not nl_avail():
                self._info(
                    "No LLM engine is enabled. Add an enabled 'llm_models' entry (gemini, openai or anthropic) "
                    "to your config.yaml and restart optics live."
                )
        else:
            self._info("Natural-language mode OFF — back to keyword input.")

    def _abort_nl(self) -> None:
        if not self._nl_running:
            return
        self._nl_abort = True
        self._info("Aborting natural-language run — stopping at the next step…")

    def _append_nl_step(self, step: NLStep) -> None:
        if step.kind == NLStepKind.KEYWORD and step.result is not None:
            entry = step.result
            entry.nl_child = True
        else:
            entry = ActionResult(raw=step.text, status=ActionStatus.INFO, nl_thinking=True)
        self._append_entry(entry)

    def _run_nl_async(self, instruction: str) -> None:
        header = ActionResult(raw=f"[ai] {instruction}", status=ActionStatus.RUNNING)
        self._append_entry(header)
        self._busy = True
        self._nl_running = True
        self._nl_abort = False
        self._update_status_bar()
        self._execute_nl_worker(instruction, header)

    @work(exclusive=False)
    async def _execute_nl_worker(self, instruction: str, header: ActionResult) -> None:
        def on_step(step: NLStep) -> None:
            self._post_ui(self._append_nl_step, step)

        try:
            summary = await asyncio.to_thread(
                functools.partial(
                    self.controller.run_natural_language,
                    instruction,
                    on_step,
                    lambda: self._nl_abort,
                )
            )
            header.status = {
                NLRunStatus.PASS: ActionStatus.PASS,
                NLRunStatus.UNVERIFIED: ActionStatus.WARN,
            }.get(summary.status, ActionStatus.FAIL)
            header.elapsed = summary.elapsed
            header.message = format_nl_summary(summary)
        except Exception as exc:  # noqa: BLE001 - never crash the UI
            header.status = ActionStatus.FAIL
            header.message = f"{type(exc).__name__}: {exc}"
        finally:
            self._busy = False
            self._nl_running = False
            self._refresh_entry(header)
            self._update_status_bar()

    def _handle_command(self, text: str) -> None:
        parts = text.split(maxsplit=1)
        command = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        handlers: dict[str, Callable[[str], None]] = {
            "/save": self._cmd_save,
            "/device": self._cmd_device,
            "/elements": self._cmd_elements,
            "/screenshot": self._cmd_screenshot,
            "/help": self._cmd_help,
            "/quit": self._cmd_quit,
            "/exit": self._cmd_quit,
        }
        handler = handlers.get(command)
        if handler is None:
            self._info(f"Unknown command: {command} — available: {' '.join(handlers)}")
            return
        handler(arg)

    def _cmd_save(self, arg: str) -> None:
        tokens = arg.split()
        if len(tokens) != 2:
            self._info("Usage: /save <test_case> <module_name>")
            return
        test_case, module_name = tokens
        allow_append = self._save_armed == (test_case, module_name)
        try:
            result = self.controller.save(test_case, module_name, allow_append=allow_append)
        except SaveConflictError as conflict:
            self._save_armed = (test_case, module_name)
            existing = ", ".join(f"{kind} '{name}'" for kind, name in conflict.conflicts)
            self._info(
                f"{existing} already exist(s). Re-run the same /save to append, "
                "or run /save with a different name."
            )
            return
        except Exception as exc:  # noqa: BLE001
            self._save_armed = None
            self._info(f"Save failed: {exc}")
            return
        self._save_armed = None
        verb = "Appended" if (result.appended_module or result.appended_test_case) else "Saved"
        self._info(
            f"{verb} {result.step_count} step(s) → module '{result.module_name}' in "
            f"{result.modules_path}, test case '{result.test_case}' in {result.test_cases_path}"
        )
        if result.artifacts_path:
            count = len(os.listdir(result.artifacts_path))
            self._info(f"Snapshotted {count} artifact(s) → {result.artifacts_path}")

    def _cmd_device(self, arg: str) -> None:
        if not self.controller.supports_device_switching():
            self._info(
                f"Device switching is available for Appium sessions only — this session "
                f"uses {self.controller.driver_type}."
            )
            return
        if arg:
            self._switch_device(arg)
            return
        devices = self.controller.list_devices()
        if not devices:
            self._info("No connected devices found (adb / idevice_id).")
            return
        active = self.controller.active_target()
        items: list[tuple[str, str]] = []
        for udid, platform in devices:
            label = f"{udid}  ({platform})"
            if active.endswith(udid):
                label += "  (active)"
            items.append((label, udid))
        self.open_overlay("Select device", items, self._switch_device)

    def _switch_device(self, serial: str) -> None:
        self._info(f"Switching to device {serial}…")
        try:
            self.controller.switch_device(serial)
        except Exception as exc:  # noqa: BLE001
            self._info(f"Device switch failed: {exc}")
            return
        self._update_status_bar()
        self._info(f"Active device is now {serial}")

    def _cmd_elements(self, _arg: str) -> None:
        self.open_popup("Elements", format_elements_text(self.controller))

    def _cmd_screenshot(self, _arg: str) -> None:
        if self._busy:
            self._info(_BUSY_MESSAGE)
            return
        self._busy = True
        pending = ActionResult(raw="/screenshot", status=ActionStatus.RUNNING)
        self._append_entry(pending)
        self._capture_screenshot_worker(pending)

    @work(exclusive=False)
    async def _capture_screenshot_worker(self, pending: ActionResult) -> None:
        try:
            path = await asyncio.to_thread(self.controller.capture_screenshot)
            pending.status = ActionStatus.INFO
            pending.message = f"Screenshot saved → {path}"
        except Exception as exc:  # noqa: BLE001
            pending.status = ActionStatus.FAIL
            pending.message = f"Screenshot failed: {exc}"
        finally:
            self._busy = False
            self._refresh_entry(pending)
            self._update_status_bar()

    def _cmd_help(self, _arg: str) -> None:
        self.open_popup("Help", _HELP_TEXT)

    def _cmd_quit(self, _arg: str) -> None:
        self._request_quit()

    def _request_quit(self) -> None:
        if not self.controller.saved and self.controller.recorded and not self._quit_armed:
            self._quit_armed = True
            self._info(
                f"{len(self.controller.recorded)} recorded step(s) are unsaved. "
                "Use /save <test_case> <module_name> to keep them, or /quit again to "
                "discard and exit."
            )
            return
        self.exit()

    # -- Device hot-plug monitor ------------------------------------------------

    async def _auto_init_device(self, serial: str) -> None:
        """Switch to a freshly connected device and launch the app (best effort)."""
        if self._busy:
            self._info(f"New device detected: {serial} — run /device to switch when ready")
            return
        self._info(f"New device connected: {serial} — initializing…")
        try:
            await asyncio.to_thread(self.controller.switch_device, serial)
            self._update_status_bar()
            self._info(f"Active device: {serial}")
            self._run_keyword_async("launch_app")
        except Exception as exc:  # noqa: BLE001 - reported to the user and never crashes
            self._info(f"Auto-init for {serial} failed: {exc}")

    @work(exclusive=True)
    async def _start_device_monitor(self) -> None:
        """Poll adb every 3 s; auto-initialize any newly connected device."""
        self._known_devices = await self._poll_devices() or []
        while True:
            await asyncio.sleep(3)
            devices = await self._poll_devices()
            if devices is None:
                continue
            new_serials = [d for d in devices if d not in self._known_devices]
            self._known_devices = list(devices)
            for serial in new_serials:
                await self._auto_init_device(serial)

    async def _poll_devices(self) -> list[str] | None:
        try:
            return await asyncio.to_thread(self.controller.list_android_devices)
        except Exception:  # noqa: BLE001 - transient adb hiccup retried next tick
            return None
