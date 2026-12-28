"""Audit-fix regressions: case path containment, name/tag validation, atomic saves,
case-file validation before spend, download allowlist/caps, and the disabled imagine path."""
import json
import os
import shutil
import tempfile

import numpy as np
from PIL import Image

from i2s import falio
from i2s.case import Case, new_case, validate_name, validate_tag


def _make_case(d):
    src = os.path.join(d, "in.png")
    Image.new("RGB", (64, 48), (180, 120, 90)).save(src)
    return new_case(os.path.join(d, "case"), src, subject="thing")


def test_case_paths_stay_inside_root():
    d = tempfile.mkdtemp(prefix="i2s_sec_")
    try:
        case = _make_case(d)
        for bad in ("../escape.png", "..", "/etc/passwd"):
            try:
                case.p("views", bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f"path not refused: {bad!r}")
        # a symlinked subdirectory must not redirect a write outside the case
        outside = os.path.join(d, "outside")
        os.makedirs(outside)
        os.symlink(outside, os.path.join(case.root, "views", "linkdir"))
        try:
            case.p("views", "linkdir", "x.png", mk=True)
        except ValueError:
            pass
        else:
            raise AssertionError("symlinked subdir escape not refused")
        assert not os.path.exists(os.path.join(outside, "x.png"))
        return "traversal and symlink escapes refused"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_name_and_tag_validation():
    for bad in ("../x", "a/b", "a\\b", "..", "", ".hidden", "a..b"):
        try:
            validate_name(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"name not refused: {bad!r}")
    assert validate_tag("final-1") == "final-1"
    try:
        validate_tag("../../etc/passwd")
    except ValueError:
        pass
    else:
        raise AssertionError("tag traversal not refused")
    return "names and tags validated"


def test_case_validation_rejects_bad_budget_and_views():
    d = tempfile.mkdtemp(prefix="i2s_sec_")
    try:
        case = _make_case(d)
        for mutate in (
                lambda c: c.__setitem__("settings", {"budget_usd": 10 ** 9}),
                lambda c: c.__setitem__("views", {"../evil": {"role": "train"}}),
                lambda c: c.__setitem__("work", {"size": [10 ** 6, 10], "aspect": "1:1"})):
            cfg = json.load(open(case.cfg_path))
            mutate(cfg)
            json.dump(cfg, open(case.cfg_path, "w"))
            try:
                Case(case.root)
            except (ValueError, SystemExit):
                pass
            else:
                raise AssertionError("invalid case.json accepted")
            # restore a valid case for the next mutation
            case2 = _make_case(os.path.join(d, "restore")) if False else None
            del case2
            # rewrite the good config from the in-memory copy
            good = dict(case.cfg)
            json.dump(good, open(case.cfg_path, "w"))
        return "budget, view-name and size tampering refused on load"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_download_allowlist_and_scheme():
    for bad in ("http://storage.googleapis.com/x", "https://example.com/x", "file:///etc/passwd",
                "https://evilfal.ai.example.com/x"):
        try:
            falio.download(bad, "/tmp/never-downloaded-i2s")
        except ValueError:
            pass
        else:
            raise AssertionError(f"download not refused: {bad}")
    assert not os.path.exists("/tmp/never-downloaded-i2s")
    return "non-https and non-allowlisted downloads refused"


def test_scrub_removes_signed_urls():
    out = falio.scrub({"image": {"url": "https://storage.googleapis.com/x?sig=abc"},
                         "nested": ["https://v3.fal.media/y?token=z"], "n": 3})
    assert "sig=" not in json.dumps(out) and "token=z" not in json.dumps(out)
    assert out["n"] == 3
    return "signed URLs scrubbed from stored JSON"


def test_imagine_is_disabled_and_makes_no_paid_call():
    from i2s.inputs import imagine
    try:
        imagine("a thing", "/tmp/never-imagined-i2s.png")
    except SystemExit as e:
        assert "disabled" in str(e)
    else:
        raise AssertionError("imagine did not refuse")
    assert not os.path.exists("/tmp/never-imagined-i2s.png")
    return "imagine disabled, no unguarded paid call"


def test_atomic_save_leaves_no_tmp_and_valid_json():
    d = tempfile.mkdtemp(prefix="i2s_sec_")
    try:
        case = _make_case(d)
        case.status("probe")
        leftovers = [f for f in os.listdir(case.root) if f.startswith(".tmp-")]
        assert not leftovers, leftovers
        cfg = json.load(open(case.cfg_path))
        assert cfg["status"]["probe"]
        return "case.json saved atomically"
    finally:
        shutil.rmtree(d, ignore_errors=True)
