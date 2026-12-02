from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from textual.containers import VerticalScroll
from textual.widgets import Input, OptionList, Static

from optics_framework.helper.live import (
    ActionResult,
    ActionStatus,
    NLRunStatus,
    NLStep,
    NLStepKind,
    NLSummary,
    SaveConflictError,
    SaveResult,
)
from optics_framework.helper.live_tui import (
    LiveTUI,
    SelectionModal,
    TextPopupModal,
)

pytestmark = pytest.mark.white_box


class _StubController:
    def __init__(self, *, saved: bool = True, recorded: list | None = None, conflict: bool = False):
        self.saved = saved
        self.recorded = recorded if recorded is not None else []
        self.live_log_path = None
        self.driver_type = "appium"
        self.target = "android:emulator-5554"
        self.conflict = conflict
        self.ran_keywords: list[str] = []
        self.switched: list[str] = []
        self.save_calls: list[tuple[str, str, bool]] = []
        self.nl_gate: threading.Event | None = None
        self.nl_started: threading.Event | None = None

    def active_target(self) -> str:
        return self.target

    def keyword_names(self) -> list[str]:
        return ["enter_text", "launch_app", "press_element"]

    def keyword_signature(self, keyword: str) -> str | None:
        sigs = {
            "launch_app": "launch_app",
            "press_element": "press_element <element> [index]",
            "enter_text": "enter_text <element> <text>",
        }
        return sigs.get(keyword)

    def element_names(self) -> list[str]:
        return ["login_btn", "username_box"]

    def element_first_locator(self, name: str) -> str | None:
        return {"login_btn": "//button[@id='login']", "username_box": "id:username"}.get(name)

    def supports_device_switching(self) -> bool:
        return True

    def supports_adb_hotplug(self) -> bool:
        return False

    def list_devices(self) -> list[tuple[str, str]]:
        return [("emulator-5554", "android"), ("ABCD1234", "android")]

    def switch_device(self, serial: str) -> None:
        self.switched.append(serial)
        self.target = f"android:{serial}"

    def natural_language_available(self) -> bool:
        return True

    def run_keyword(self, raw: str) -> ActionResult:
        self.ran_keywords.append(raw)
        return ActionResult(
            raw=raw,
            keyword=raw.split()[0],
            status=ActionStatus.PASS,
            elapsed=0.05,
            strategy="XPath",
        )

    def capture_screenshot(self) -> str:
        return "/tmp/shot.png"

    def save(self, test_case: str, module_name: str, *, allow_append: bool = False) -> SaveResult:
        self.save_calls.append((test_case, module_name, allow_append))
        if self.conflict and not allow_append:
            raise SaveConflictError([("module", module_name)])
        return SaveResult(
            modules_path="modules/modules.csv",
            test_cases_path="test_cases/test_cases.csv",
            elements_path="test_data/elements.csv",
            artifacts_path=None,
            test_case=test_case,
            module_name=module_name,
            step_count=1,
            appended_module=allow_append,
            appended_test_case=allow_append,
        )

    def run_natural_language(self, instruction: str, on_step, should_abort) -> NLSummary:
        if self.nl_started is not None:
            self.nl_started.set()
        if self.nl_gate is not None:
            self.nl_gate.wait(timeout=2)
        if should_abort():
            return NLSummary(instruction=instruction, status=NLRunStatus.ABORTED, steps=0, elapsed=0.02)
        on_step(NLStep(kind=NLStepKind.THINKING, text="tap the login button"))
        on_step(
            NLStep(
                kind=NLStepKind.KEYWORD,
                text="press_element ${login_btn}",
                result=ActionResult(
                    raw="press_element ${login_btn}",
                    keyword="press_element",
                    status=ActionStatus.PASS,
                    elapsed=0.04,
                    strategy="XPath",
                ),
            )
        )
        return NLSummary(instruction=instruction, status=NLRunStatus.PASS, steps=1, elapsed=0.1)


def _history_text(app: LiveTUI) -> str:
    return "\n".join(str(w.render()) for w in app.query("#history .history-entry"))


@pytest.mark.parametrize("word", ["quit", "exit", "Quit", "/quit"])
async def test_bare_quit_and_exit_behave_like_slash_quit(word):
    app = LiveTUI(SimpleNamespace(saved=True, recorded=[]))
    async with app.run_test() as pilot:
        await pilot.press(*word, "enter")
        await pilot.pause()
        assert app.is_running is False


async def test_unsaved_steps_arm_quit_and_second_quit_exits():
    ctrl = SimpleNamespace(saved=False, recorded=[("launch_app", [])])
    app = LiveTUI(ctrl)
    async with app.run_test() as pilot:
        await pilot.press(*"/quit", "enter")
        await pilot.pause()
        assert app.is_running is True
        assert "1 recorded step(s) are unsaved" in _history_text(app)

        await pilot.press(*"/quit", "enter")
        await pilot.pause()
        assert app.is_running is False


async def test_help_popup_fits_a_short_terminal_by_scrolling():
    app = LiveTUI(SimpleNamespace(saved=True, recorded=[]))
    async with app.run_test(size=(100, 12)) as pilot:
        await pilot.press(*"/help", "enter")
        await pilot.pause()
        assert isinstance(app.screen, TextPopupModal)
        dlg = app.screen.query_one(".popup-dialog")
        scroll = app.screen.query_one("#popup-scroll", VerticalScroll)
        hint = app.screen.query_one("#popup-hint", Static)
        assert dlg.region.y >= 0
        assert dlg.region.bottom <= 12
        assert hint.region.bottom <= 12
        assert scroll.max_scroll_y > 0
        assert hint.display is True

        for _ in range(10):
            await pilot.press("pagedown")
        await pilot.pause()
        assert scroll.scroll_y > 0
        assert "Press Esc to close this help." in str(app.screen.query_one("#popup-text", Static).render())

        await pilot.press("escape")
        await pilot.pause()
        assert len(app.screen_stack) == 1


async def test_short_popup_renders_without_scroll_hint():
    app = LiveTUI(SimpleNamespace(saved=True, recorded=[]))
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.press(*"/elements", "enter")
        await pilot.pause()
        assert isinstance(app.screen, TextPopupModal)
        assert "No named elements found in this project." in str(
            app.screen.query_one("#popup-text", Static).render()
        )
        assert app.screen.query_one("#popup-hint", Static).display is False


async def test_keyword_and_element_completions_and_signature_hint():
    ctrl = _StubController()
    app = LiveTUI(ctrl)
    async with app.run_test(size=(100, 30)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        inp = app.query_one("#command-input", Input)
        menu = app.query_one("#completions", OptionList)

        await pilot.press(*"pre")
        await pilot.pause()
        assert menu.display is True
        assert menu.highlighted is None

        await pilot.press("tab", "enter")
        await pilot.pause()
        assert inp.value == "press_element"
        assert str(app.query_one("#signature-hint", Static).render()) == "<element> [index]"

        await pilot.press(*" ${log", "tab", "enter")
        await pilot.pause()
        assert inp.value == "press_element ${login_btn}"

        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "press_element ${login_btn}" in ctrl.ran_keywords
        assert "✓ press_element ${login_btn}" in _history_text(app)


async def test_up_and_down_recall_command_history():
    ctrl = _StubController()
    app = LiveTUI(ctrl)
    async with app.run_test(size=(100, 30)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()
        inp = app.query_one("#command-input", Input)

        await pilot.press(*"launch_app", "enter")
        await app.workers.wait_for_complete()
        await pilot.press(*"press_element ${login_btn}", "enter")
        await app.workers.wait_for_complete()

        await pilot.press("up")
        assert inp.value == "press_element ${login_btn}"
        await pilot.press("up")
        assert inp.value == "launch_app"
        await pilot.press("down")
        assert inp.value == "press_element ${login_btn}"
        await pilot.press("down")
        assert inp.value == ""


async def test_keyword_browser_and_device_picker_modals():
    ctrl = _StubController()
    app = LiveTUI(ctrl)
    async with app.run_test(size=(100, 30)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()

        await pilot.press("ctrl+k")
        await pilot.pause()
        assert isinstance(app.screen, SelectionModal)
        await pilot.press("down", "enter")
        await pilot.pause()
        assert len(app.screen_stack) == 1
        assert app.query_one("#command-input", Input).value == "launch_app "

        app.query_one("#command-input", Input).value = ""
        await pilot.press(*"/device", "enter")
        await pilot.pause()
        assert isinstance(app.screen, SelectionModal)
        await pilot.press("down", "enter")
        await pilot.pause()
        assert ctrl.switched == ["ABCD1234"]
        assert "android:ABCD1234" in str(app.query_one("#status-bar", Static).render())


async def test_save_conflict_arms_and_confirms_append():
    ctrl = _StubController(conflict=True)
    app = LiveTUI(ctrl)
    async with app.run_test(size=(100, 30)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()

        await pilot.press(*"/save TC Mod", "enter")
        await pilot.pause()
        assert "already exist(s)" in _history_text(app)
        assert ctrl.save_calls == [("TC", "Mod", False)]

        await pilot.press(*"/save TC Mod", "enter")
        await pilot.pause()
        assert "Appended 1 step(s)" in _history_text(app)
        assert ctrl.save_calls == [("TC", "Mod", False), ("TC", "Mod", True)]


async def test_nl_mode_streams_steps_and_ctrl_x_aborts():
    ctrl = _StubController()
    app = LiveTUI(ctrl)
    async with app.run_test(size=(100, 30)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()

        await pilot.press("ctrl+n")
        await pilot.pause()
        assert str(app.query_one("#input-prefix", Static).render()) == "ai › "

        await pilot.press(*"click login", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        history = _history_text(app)
        assert "thinking: tap the login button" in history
        assert "press_element ${login_btn}" in history
        assert "done · 1 step(s)" in history

        ctrl.nl_started = threading.Event()
        ctrl.nl_gate = threading.Event()
        await pilot.press(*"abort me", "enter")
        await pilot.pause()
        assert ctrl.nl_started.wait(timeout=2)
        await pilot.press("ctrl+x")
        ctrl.nl_gate.set()
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "aborted · 0 step(s)" in _history_text(app)


async def test_elements_popup_lists_named_elements_and_locators():
    ctrl = _StubController()
    app = LiveTUI(ctrl)
    async with app.run_test(size=(100, 30)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.press(*"/elements", "enter")
        await pilot.pause()
        assert isinstance(app.screen, TextPopupModal)
        popup = str(app.screen.query_one("#popup-text", Static).render())
        assert "login_btn" in popup
        assert "//button[@id='login']" in popup


async def test_screenshot_command_runs_in_worker_and_logs_path():
    ctrl = _StubController()
    app = LiveTUI(ctrl)
    async with app.run_test(size=(100, 30)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.press(*"/screenshot", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "Screenshot saved → /tmp/shot.png" in _history_text(app)


async def test_shift_tab_cycles_back_and_escape_hides_completions():
    ctrl = _StubController()
    app = LiveTUI(ctrl)
    async with app.run_test(size=(100, 30)) as pilot:
        await app.workers.wait_for_complete()
        menu = app.query_one("#completions", OptionList)

        await pilot.press("tab")
        await pilot.pause()
        assert menu.display is True
        await pilot.press("shift+tab")
        assert menu.highlighted == 2
        await pilot.press("shift+tab")
        assert menu.highlighted == 1
        await pilot.press("escape")
        assert menu.display is False


async def test_ctrl_c_arms_unsaved_quit_and_exits_on_second_press():
    ctrl = SimpleNamespace(saved=False, recorded=[("launch_app", [])])
    app = LiveTUI(ctrl)
    async with app.run_test() as pilot:
        await pilot.press("ctrl+c")
        await pilot.pause()
        assert app.is_running is True
        assert "1 recorded step(s) are unsaved" in _history_text(app)

        await pilot.press("ctrl+c")
        await pilot.pause()
        assert app.is_running is False


async def test_clicking_history_keeps_input_focus_and_handles_errors_cleanly():
    class _BrokenController(_StubController):
        def supports_device_switching(self) -> bool:
            return False

        def run_keyword(self, raw: str) -> ActionResult:
            if raw == "boom":
                raise RuntimeError("driver crashed")
            return super().run_keyword(raw)

    ctrl = _BrokenController()
    app = LiveTUI(ctrl)
    async with app.run_test(size=(100, 24)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.click("#history")
        assert app.focused.id == "command-input"

        await pilot.press(*"/bogus", "enter")
        await pilot.press(*"/save only_one", "enter")
        await pilot.press(*"/device", "enter")
        await pilot.press(*"boom", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        history = _history_text(app)
        assert "Unknown command: /bogus" in history
        assert "Usage: /save <test_case> <module_name>" in history
        assert "Device switching is available for Appium sessions only" in history
        assert "RuntimeError: driver crashed" in history


def test_live_main_runs_textual_tui_under_stderr_redirect(tmp_path, monkeypatch):
    from optics_framework.helper import live as live_mod

    events_seen = []

    class _FakeController:
        def __init__(self, folder):
            events_seen.append(("init", folder))
            self.live_log_path = None

        def teardown(self):
            events_seen.append(("teardown", None))

    class _FakeTUI:
        def __init__(self, ctrl):
            events_seen.append(("tui_init", ctrl))

        def run(self):
            events_seen.append(("tui_run", None))

    monkeypatch.setattr(live_mod, "LiveController", _FakeController)
    monkeypatch.setattr("optics_framework.helper.live_tui.LiveTUI", _FakeTUI)
    monkeypatch.setattr("optics_framework.helper.updates.refresh_in_background", lambda _src: None)
    monkeypatch.setattr("optics_framework.helper.updates.notice_lines", lambda: [])
    monkeypatch.setenv("TEMP", str(tmp_path))

    live_mod.live_main(str(tmp_path))

    assert [name for name, _val in events_seen] == ["init", "tui_init", "tui_run", "teardown"]


async def test_empty_submit_keeps_next_keystroke_completions_working():
    ctrl = _StubController()
    app = LiveTUI(ctrl)
    async with app.run_test(size=(100, 30)) as pilot:
        await app.workers.wait_for_complete()
        menu = app.query_one("#completions", OptionList)

        await pilot.press("enter")
        await pilot.pause()
        await pilot.press(*"pre")
        await pilot.pause()
        assert menu.display is True


async def test_running_command_after_quit_warning_rearms_unsaved_guard():
    ctrl = _StubController(saved=False, recorded=[("launch_app", [])])
    app = LiveTUI(ctrl)
    async with app.run_test(size=(100, 30)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.press(*"/quit", "enter")
        await pilot.pause()
        assert app.is_running is True

        await pilot.press(*"launch_app", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        await pilot.press(*"/quit", "enter")
        await pilot.pause()
        assert app.is_running is True
