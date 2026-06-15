"""Phase 2 OFFLINE test: registry parsing, surfaces, fingerprint, dedup.

No network, no curl_cffi, no key. Uses a synthetic payload that mirrors the
REAL getAvailableModels shapes discovered in Phase 1:
  * surface keys always present, value `null` when unsupported
  * markdownChat has no finalModelName
  * restrictedAccessModelsInPickerConfig uses a BASE codename (suffix stripped)

Run:
    python scripts/test_phase2.py
Expected: each check prints OK and it ends with ALL_PHASE2_OFFLINE_OK.
"""
from __future__ import annotations

import copy
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from notionai2api.models.registry import (  # noqa: E402
    ModelNotFoundError,
    ModelNotUsableError,
    ModelRegistry,
    parse_models_response,
    pick_surface,
    slugify,
)


def _wf(name):
    return {"finalModelName": name, "beta": True}


def _mc():
    return {"beta": True}


# Synthetic catalog covering every surface combination we saw live.
SAMPLE = {
    "models": [
        {"model": "oatmeal-cookie", "modelMessage": "GPT-5.2", "modelFamily": "openai",
         "displayGroup": "fast", "isDisabled": False,
         "workflow": _wf("oatmeal-cookie"), "markdownChat": _mc(), "customAgent": _wf("oatmeal-cookie")},
        {"model": "galette-medium-thinking", "modelMessage": "Gemini 3.1 Pro", "modelFamily": "gemini",
         "displayGroup": "intelligent", "isDisabled": False,
         "workflow": _wf("galette-medium-thinking"), "markdownChat": _mc(), "customAgent": None},
        {"model": "fireworks-kimi-k2.6", "modelMessage": "Kimi K2.6", "modelFamily": "mystery",
         "displayGroup": "intelligent", "isDisabled": False,
         "workflow": _wf("fireworks-kimi-k2.6"), "markdownChat": None, "customAgent": None},
        {"model": "vertex-gemini-2.5-flash", "modelMessage": "Gemini 2.5 Flash", "modelFamily": "gemini",
         "displayGroup": "fast", "isDisabled": False,
         "workflow": None, "markdownChat": {"beta": False}, "customAgent": None},
        {"model": "avocado-froyo-medium", "modelMessage": "Opus 4.6", "modelFamily": "anthropic",
         "displayGroup": "intelligent", "isDisabled": False,
         "workflow": None, "markdownChat": None, "customAgent": _wf("avocado-froyo-medium")},
        {"model": "acai-budino-high", "modelMessage": "Fable 5", "modelFamily": "anthropic",
         "displayGroup": "intelligent", "isDisabled": True,
         "workflow": _wf("acai-budino-high"), "markdownChat": _mc(), "customAgent": _wf("acai-budino-high")},
    ],
    "restrictedAccessModelsInPickerConfig": [
        {"codename": "acai-budino", "modelMessage": "Fable 5",
         "modelFamily": "anthropic", "disabledReason": "trial_not_allowed"},
    ],
}


def test_slugify():
    assert slugify("Gemini 3.1 Pro") == "gemini-3.1-pro"
    assert slugify("GPT-5.4 Mini") == "gpt-5.4-mini"
    assert slugify("DeepSeek V4 Pro") == "deepseek-v4-pro"
    assert slugify("Opus 4.8") == "opus-4.8"
    print("slugify OK")


def test_parse_and_surfaces():
    table = parse_models_response(SAMPLE)
    assert set(table) == {
        "gpt-5.2", "gemini-3.1-pro", "kimi-k2.6",
        "gemini-2.5-flash", "opus-4.6", "fable-5",
    }, set(table)
    # null surfaces are NOT present
    assert table["kimi-k2.6"].has_surface("workflow")
    assert not table["kimi-k2.6"].has_surface("markdownChat")
    assert not table["gemini-2.5-flash"].has_surface("workflow")
    assert table["gemini-2.5-flash"].has_surface("markdownChat")
    # disabled reason resolved from BASE codename in picker config
    assert table["fable-5"].is_disabled
    assert table["fable-5"].disabled_reason == "trial_not_allowed"
    # full raw record retained for forward-compat
    assert table["gpt-5.2"].raw["model"] == "oatmeal-cookie"
    assert table["gpt-5.2"].family == "openai"
    print("parse + surfaces OK")


def test_pick_surface():
    table = parse_models_response(SAMPLE)
    assert pick_surface(table["gpt-5.2"]) == "workflow"          # full -> workflow
    assert pick_surface(table["gemini-3.1-pro"]) == "workflow"   # wf+mc -> workflow
    assert pick_surface(table["kimi-k2.6"]) == "workflow"        # wf only
    assert pick_surface(table["gemini-2.5-flash"]) == "markdown-chat"  # mc only
    for bad in ("opus-4.6", "fable-5"):  # customAgent-only, disabled
        try:
            pick_surface(table[bad])
            raise AssertionError(f"{bad} should be unusable")
        except ModelNotUsableError:
            pass
    print("pick_surface OK")


def test_registry_dedup_and_resolve():
    reg = ModelRegistry()
    fp_a = reg.ingest_raw("space-A", SAMPLE)
    fp_b = reg.ingest_raw("space-B", copy.deepcopy(SAMPLE))
    # identical catalogs -> same fingerprint AND the same shared table object
    assert fp_a == fp_b
    assert reg._table("space-A") is reg._table("space-B"), "dedup must share table"
    # only callable models listed (4 of 6: gpt-5.2, gemini-3.1-pro, kimi, gemini-2.5-flash)
    ids = reg.usable_ids("space-A")
    assert ids == ["gemini-2.5-flash", "gemini-3.1-pro", "gpt-5.2", "kimi-k2.6"], ids
    # resolve by id and by raw codename
    assert reg.resolve("space-A", "gpt-5.2").codename == "oatmeal-cookie"
    assert reg.resolve("space-A", "galette-medium-thinking").id == "gemini-3.1-pro"
    # unknown id raises
    try:
        reg.resolve("space-A", "does-not-exist")
        raise AssertionError("should not resolve")
    except ModelNotFoundError:
        pass
    # a disable flip changes the fingerprint on re-ingest
    flipped = copy.deepcopy(SAMPLE)
    flipped["models"][2]["workflow"] = None  # kimi loses its only surface
    fp_c = reg.ingest_raw("space-A", flipped)
    assert fp_c != fp_a
    assert "kimi-k2.6" not in reg.usable_ids("space-A")
    print("registry dedup + resolve OK")


def main() -> int:
    test_slugify()
    test_parse_and_surfaces()
    test_pick_surface()
    test_registry_dedup_and_resolve()
    print("ALL_PHASE2_OFFLINE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
