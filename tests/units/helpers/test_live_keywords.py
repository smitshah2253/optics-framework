from types import SimpleNamespace

import pytest

from optics_framework.api.flow_control import raw_params
from optics_framework.common import test_context
from optics_framework.common.agent_core import Focus
from optics_framework.common.error import Code
from optics_framework.common.models import ElementData
from optics_framework.helper.live import ActionStatus, LiveController

pytestmark = pytest.mark.white_box


class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))


def _launch_stub(url, timeout="30"):
    """Stand-in whose signature can't accept three positional args."""
    raise AssertionError("should never be called")


def _controller(keyword_map):
    ctrl = LiveController.__new__(LiveController)
    ctrl.keyword_map = keyword_map
    ctrl._action_keyword = None
    ctrl.recorded = []
    ctrl.saved = True
    ctrl._focus = Focus()
    ctrl._elements_loaded = True
    ctrl.session = SimpleNamespace(elements=ElementData())
    return ctrl


def test_a_live_keyword_sees_the_suite_name_of_its_locator():
    seen = []
    ctrl = _controller({"press_element": lambda element: seen.append(test_context.element_names.get({}).get(element))})
    ctrl.session = SimpleNamespace(elements=ElementData(elements={"login_button": ["//login"]}))

    assert ctrl.run_keyword("press_element ${login_button}").status is ActionStatus.PASS
    assert seen == ["login_button"]


def test_an_agent_call_keeps_the_suite_name_when_other_params_follow():
    seen = []
    ctrl = _controller({"press_element": lambda element, timeout: seen.append(test_context.element_names.get({}).get(element))})
    ctrl.session = SimpleNamespace(elements=ElementData(elements={"login_button": ["//login"]}))

    ctrl._agent_call("press_element", {"element": "${login_button}", "timeout": "5"})

    assert seen == ["login_button"]


def test_a_live_keyword_gets_its_raw_params_unresolved():
    seen = []

    @raw_params(0, 1)
    def evaluate(expression, target=None):
        seen.append((expression, target))

    ctrl = _controller({"evaluate": evaluate})

    assert ctrl.run_keyword("evaluate ${total} target=${result}").status is ActionStatus.PASS
    assert seen == [("${total}", "${result}")]


def test_an_undefined_live_element_fails_as_e0901():
    result = _controller({"press_element": lambda element: None}).run_keyword("press_element ${missing}")

    assert result.status is ActionStatus.FAIL
    assert result.error.code is Code.E0901


def test_type_error_surfaces_as_friendly_signature_hint():
    ctrl = _controller({"launch_app": _launch_stub})

    result = ctrl.run_keyword("launch_app one two three")

    assert result.status is ActionStatus.FAIL
    assert result.message == (
        "Couldn't run 'launch_app': expected <url> [timeout] — "
        "check `optics list` or Tab-complete for the signature."
    )


def test_unknown_keyword_suggests_closest_match():
    ctrl = _controller({"launch_app": _Recorder()})

    result = ctrl.run_keyword("launche_app now")

    assert result.status is ActionStatus.FAIL
    assert result.message.endswith(" Did you mean 'launch_app'?")
    assert result.message.startswith("Unknown keyword: 'launche_app now'")
