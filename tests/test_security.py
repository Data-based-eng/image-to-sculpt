"""Audit-fix regressions: case path containment, name/tag validation, atomic saves,
case-file validation before spend, download allowlist/caps, and the disabled imagine path."""
import inspect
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


def test_no_upload_or_spend_without_opt_in():
    """Regression for round 2 item 1: with FAL_KEY set but no --allow-spend opt-in,
    prep must run offline and neither upload nor call may happen; the operator
    clamp must then cap the effective budget once spending IS opted in."""
    d = tempfile.mkdtemp(prefix="i2s_sec_")
    old_key = os.environ.get("FAL_KEY")
    os.environ["FAL_KEY"] = "test-key-not-real"
    calls = {"upload": 0, "submit": 0}

    class FakeClient:
        def upload_file(self, path):
            calls["upload"] += 1
            return "https://v3.fal.media/fake"

        def submit(self, endpoint, arguments=None):
            calls["submit"] += 1
            raise AssertionError("submit must not be reached in this test")

    try:
        import fal_client  # noqa: F401  (only its presence matters; it is never used)
    except ImportError:
        # inject a stand-in module so falio._client() can return the fake
        import sys
        import types
        sys.modules["fal_client"] = types.SimpleNamespace()
    import i2s.falio as F
    orig_client = F._client
    F._client = lambda: FakeClient()
    try:
        assert F.have_key() and not F.spend_allowed() and not F.online()
        case = _make_case(d)
        # an alpha cut-out makes prep fully offline-capable
        Image.new("RGBA", (64, 48), (180, 120, 90, 255)).save(
            os.path.join(d, "alpha_src.png"))
        src = os.path.join(d, "alpha_src.png")
        im = Image.open(src).convert("RGBA")
        arr = np.array(im)
        arr[10:40, 10:50, 3] = 0
        Image.fromarray(arr).save(case.p("ref", "alpha_mask.png"))
        from i2s.inputs import prep
        prep(case)  # must not raise, must not upload, must not spend
        assert calls == {"upload": 0, "submit": 0}, calls
        assert case.fal_spent() == 0.0
        assert json.load(open(case.cfg_path)).get("fal", []) == []
        # direct upload / call attempts are refused without the opt-in
        for fn in (lambda: F.upload(case.p("ref", "front.png"), case),
                   lambda: F.call(case, "fal-ai/moge-3", {}, "probe")):
            try:
                fn()
            except F.SpendNotAllowed:
                pass
            else:
                raise AssertionError("spend without opt-in was not refused")
        assert calls == {"upload": 0, "submit": 0}, calls
        # with opt-in, the operator clamp caps the effective budget, and a planned
        # spend above the clamp is refused BEFORE any upload
        F.enable_spend(limit=0.01)
        assert F.spend_allowed() and F.effective_budget(case) == 0.01
        try:
            F.check_budget(case, 0.02, "probe")
        except F.BudgetError:
            pass
        else:
            raise AssertionError("operator clamp was not applied")
        assert calls == {"upload": 0, "submit": 0}, calls
        return "no upload or spend without opt-in; clamp checked before upload"
    finally:
        F._client = orig_client
        F._SPEND["allowed"] = False
        F._SPEND["limit"] = None
        if old_key is None:
            os.environ.pop("FAL_KEY", None)
        else:
            os.environ["FAL_KEY"] = old_key
        shutil.rmtree(d, ignore_errors=True)


def test_new_case_rejects_preseeded_symlink():
    d = tempfile.mkdtemp(prefix="i2s_sec_")
    try:
        outside = os.path.join(d, "outside")
        os.makedirs(outside)
        root = os.path.join(d, "case")
        os.makedirs(root)
        os.symlink(outside, os.path.join(root, "ref"))
        src = os.path.join(d, "in.png")
        Image.new("RGB", (64, 48), (180, 120, 90)).save(src)
        try:
            new_case(root, src, subject="thing")
        except (ValueError, SystemExit):
            pass
        else:
            raise AssertionError("pre-seeded symlinked ref directory was accepted")
        assert not os.path.exists(os.path.join(outside, "front.png"))
        assert not os.path.exists(os.path.join(outside, "case.json"))
        return "new_case refuses a pre-seeded symlinked subdirectory"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_download_redirect_scheme_and_narrow_allowlist():
    # broad Google suffixes from round 1 are gone; only the exact storage host stays
    for bad in ("https://storage.googleapis.com.evil.com/x", "https://foo.googleapis.com/x",
                "https://bar.googleusercontent.com/x", "https://storage.googleapis.com@evil.com/x"):
        try:
            falio.download(bad, "/tmp/never-downloaded-i2s")
        except ValueError:
            pass
        else:
            raise AssertionError(f"download not refused: {bad}")
    # the redirect handler must refuse an https -> http downgrade before following it
    handler = falio._CheckedRedirectHandler()
    try:
        handler.redirect_request(None, None, 302, "Found", {}, "http://v3.fal.media/x")
    except ValueError:
        pass
    else:
        raise AssertionError("https -> http redirect downgrade was not refused")
    return "redirect scheme re-checked; Google allowlist narrowed to the exact storage host"


def test_settings_inputs_validated():
    d = tempfile.mkdtemp(prefix="i2s_sec_")
    try:
        case = _make_case(d)
        good = json.load(open(case.cfg_path))
        for bad_settings in ({"generate_views": "yes"}, {"view_set": "everything"},
                             {"fit_scale": -1}, {"fit_scale": "big"},
                             {"plan": [["delete", None]]}, {"plan": [["fit", "everything"]]},
                             {"plan": [["cut", "sideways"]]}, {"res": 8192}, {"hull_res": 8192}):
            cfg = json.loads(json.dumps(good))
            cfg["settings"].update(bad_settings)
            json.dump(cfg, open(case.cfg_path, "w"))
            try:
                Case(case.root)
            except (ValueError, SystemExit):
                pass
            else:
                raise AssertionError(f"bad settings accepted: {bad_settings}")
        return "generate_views, view_set, plan, fit_scale and grid resolutions validated"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_voxel_total_and_npz_uncompressed_caps():
    from i2s.case import MAX_VOXELS, check_npz_uncompressed
    from i2s.sdf import Field
    try:
        Field(np.zeros((100, 100, 7000), np.float32), (0, 0, 0), 0.01)
    except ValueError:
        pass
    else:
        raise AssertionError("oversized voxel grid was accepted")
    assert 100 * 100 * 7000 > MAX_VOXELS
    d = tempfile.mkdtemp(prefix="i2s_sec_")
    try:
        path = os.path.join(d, "big.npz")
        np.savez_compressed(path, a=np.zeros(200_000_000, np.uint8))  # ~200 MB of zeros, tiny compressed
        assert os.path.getsize(path) < 5 * 1024 * 1024
        try:
            check_npz_uncompressed(path, cap=64 * 1024 * 1024)
        except ValueError:
            pass
        else:
            raise AssertionError("npz uncompressed expansion was not capped")
        return "voxel-total cap and npz uncompressed cap enforced"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_image_format_allowlist():
    d = tempfile.mkdtemp(prefix="i2s_sec_")
    try:
        src = os.path.join(d, "in.bmp")
        Image.new("RGB", (64, 48), (180, 120, 90)).save(src)  # BMP is not on the allowlist
        try:
            new_case(os.path.join(d, "case"), src, subject="thing")
        except (ValueError, SystemExit):
            pass
        else:
            raise AssertionError("BMP input was accepted")
        return "non-allowlisted image format refused"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_prep_select_offline_refuses_cleanly():
    """Round 3 LOW 1: prep --select in offline mode must refuse with a clear
    SystemExit, not crash with KeyError on the missing online result."""
    d = tempfile.mkdtemp(prefix="i2s_sec_")
    try:
        case = _make_case(d)
        from i2s.inputs import prep
        try:
            prep(case, select="the subject")
        except SystemExit as e:
            assert "offline" in str(e) and "--allow-spend" in str(e), str(e)
        except KeyError as e:
            raise AssertionError(f"prep --select offline raised KeyError instead of a clean refusal: {e}")
        else:
            raise AssertionError("prep --select offline did not refuse")
        return "prep --select offline refuses cleanly (SystemExit, no KeyError)"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_inflate_voxel_total_precheck():
    """Round 3 LOW 2: the inflate path must run the same pre-allocation voxel-total
    check as carve, before allocating its grid."""
    from i2s.hull import check_grid_total
    try:
        check_grid_total((500, 500, 500), "probe grid")
    except ValueError:
        pass
    else:
        raise AssertionError("oversized grid passed the total check")
    assert check_grid_total((10, 10, 10), "probe grid") == 1000
    # and the check is wired into inflate itself, before np.zeros
    import inspect

    from i2s import hull
    src = inspect.getsource(hull.inflate)
    assert src.index("check_grid_total") < src.index("np.zeros"), "inflate allocates before checking"
    src = inspect.getsource(hull.carve)
    assert src.index("check_grid_total") < src.index("np.ones"), "carve allocates before checking"
    return "inflate and carve both pre-check the voxel total before allocating"


def test_blender_npz_cap_and_format_case():
    """Round 3 LOW 4: the Blender-side loader carries the uncompressed npz cap, and
    the image format checks compare case-insensitively."""
    build = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "skills", "image-to-sculpt", "scripts", "blender", "build.py")
    src = open(build).read()
    assert "MAX_NPZ_UNCOMPRESSED_BYTES" in src and "load_npz_capped" in src
    assert 'z = np.load(path)' not in src and 'np.load(JOB' not in src
    from i2s import case as casemod
    from i2s import inputs as inputsmod
    # since round 4 both paths delegate to the one checked opener; the
    # case-insensitive comparison lives there
    assert '.upper() not in ALLOWED_IMAGE_FORMATS' in inspect.getsource(casemod.open_image_checked)
    assert 'open_image_checked' in inspect.getsource(casemod.normalise_input)
    assert 'open_image_checked' in inspect.getsource(inputsmod._open_image_capped)
    # the Blender cap logic itself, exercised without bpy by extracting the helper
    import zipfile  # noqa: F401
    ns = {"np": np, "os": os}
    start = src.index("MAX_NPZ_UNCOMPRESSED_BYTES")
    end = src.index("return np.load(path)", start) + len("return np.load(path)")
    exec(src[start:end], ns)
    ns["MAX_NPZ_UNCOMPRESSED_BYTES"] = 64 * 1024 * 1024  # shrink the cap for the test file
    d = tempfile.mkdtemp(prefix="i2s_sec_")
    try:
        path = os.path.join(d, "big.npz")
        np.savez_compressed(path, a=np.zeros(200_000_000, np.uint8))
        try:
            ns["load_npz_capped"](path)
        except ValueError:
            pass
        else:
            raise AssertionError("Blender-side npz cap did not refuse the oversized file")
        return "Blender npz loads capped; format checks case-insensitive"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_case_internal_open_refuses_disallowed_format():
    """Round 4 LOW 1: a previously bare case-internal open path (maps.View loading a
    view image) must refuse a disallowed format through the checked opener."""
    d = tempfile.mkdtemp(prefix="i2s_sec_")
    try:
        case = _make_case(d)
        # a BMP wearing a .png name, where a generated/imported view would sit
        bmp = os.path.join(d, "evil.bmp")
        Image.new("RGB", (64, 48), (10, 20, 30)).save(bmp)
        shutil.copy2(bmp, case.p("views", "evil.png"))
        Image.new("L", (64, 48), 255).save(case.p("views", "evil_mask.png"))
        cfg = json.load(open(case.cfg_path))
        cfg["views"]["evil"] = {"role": "train", "requested": {"az": 90, "el": 0}}
        json.dump(cfg, open(case.cfg_path, "w"))
        case = Case(case.root)
        from i2s.maps import View
        try:
            View(case, "evil")
        except ValueError as e:
            assert "not allowed" in str(e), str(e)
        else:
            raise AssertionError("disallowed format reached the decoder through maps.View")
        # and no bare Image.open remains outside the checked opener itself,
        # scanned across the WHOLE scripts tree (package, top-level script, Blender)
        import glob
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        scripts = os.path.join(root, "skills", "image-to-sculpt", "scripts")
        for f in glob.glob(os.path.join(scripts, "**", "*.py"), recursive=True):
            src = open(f).read()
            if os.path.basename(f) == "case.py":
                assert src.count("Image.open(") == 1, "case.py may open images only inside open_image_checked"
            else:
                assert "Image.open(" not in src, f"bare Image.open left in {f}"
        return "case-internal image opens all route through the format-checked opener"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_voxel_total_overflow_refuses_cleanly():
    """Round 4 LOW 2: extreme dimensions must refuse with a clean ValueError from
    unbounded integer arithmetic, not overflow into an unclean memory error."""
    from i2s.case import check_voxel_total
    from i2s.hull import check_grid_total
    for fn in (check_voxel_total, check_grid_total):
        try:
            fn((10**9, 10**9, 10**9), "probe grid")
        except ValueError:
            pass
        except (OverflowError, MemoryError) as e:
            raise AssertionError(f"unclean error instead of refusal: {type(e).__name__}: {e}")
        else:
            raise AssertionError("extreme dimensions were not refused")
    assert check_voxel_total((10, 10, 10)) == 1000
    return "voxel-total product uses unbounded integers and refuses cleanly"


def test_blender_reference_image_prevalidated():
    """Round 5 LOW: the job reference image is validated on both sides before
    Blender loads it: the film job and runner through the checked opener, and
    the Blender script through its local header checker."""
    import struct
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    build_path = os.path.join(root, "skills", "image-to-sculpt", "scripts", "blender", "build.py")
    src = open(build_path).read()
    assert src.index("check_image_header(JOB[") < src.index("bpy.data.images.load"), \
        "Blender loads the reference before validating it"
    # exercise the Blender-side checker without bpy by extracting it
    ns = {}
    start = src.index("MAX_IMAGE_PIXELS")
    end = src.index("def load_npz_capped", start)
    exec(src[start:end], ns)
    check = ns["check_image_header"]
    d = tempfile.mkdtemp(prefix="i2s_sec_")
    try:
        good = os.path.join(d, "ref.png")
        Image.new("RGB", (64, 48), (1, 2, 3)).save(good)
        fmt, dims = check(good)
        assert fmt == "PNG" and dims == (64, 48), (fmt, dims)
        bad = os.path.join(d, "ref.bmp")
        Image.new("RGB", (64, 48), (1, 2, 3)).save(bad)
        try:
            check(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Blender-side checker accepted a BMP reference")
        huge = os.path.join(d, "huge.png")
        with open(huge, "wb") as f:  # a header claiming 10000x5000 = 50M pixels
            f.write(b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR"
                    + struct.pack(">II", 10000, 5000) + b"\x08\x02\x00\x00\x00" + b"\x00" * 16)
        try:
            check(huge)
        except ValueError:
            pass
        else:
            raise AssertionError("Blender-side checker accepted an oversized reference")
        # library side: film.job and film.run_blender validate through the opener
        from i2s import film
        fsrc = inspect.getsource(film.job) + inspect.getsource(film.run_blender)
        assert fsrc.count("open_image_checked") >= 2, "film job/runner do not both pre-validate the reference"
        return "reference image pre-validated in the film job, the runner, and the Blender script"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_blender_header_zero_dims_and_truncation():
    """Round 6 nits: zero dimensions are refused, and truncated PNG / VP8 headers
    refuse with a clean ValueError instead of a struct.error."""
    import struct
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = open(os.path.join(root, "skills", "image-to-sculpt", "scripts", "blender", "build.py")).read()
    ns = {}
    start = src.index("MAX_IMAGE_PIXELS")
    end = src.index("def load_npz_capped", start)
    exec(src[start:end], ns)
    check = ns["check_image_header"]
    d = tempfile.mkdtemp(prefix="i2s_sec_")
    try:
        def refuse(name, data):
            p = os.path.join(d, name)
            with open(p, "wb") as f:
                f.write(data)
            try:
                check(p)
            except ValueError:
                return
            except Exception as e:
                raise AssertionError(f"{name}: unclean error {type(e).__name__}: {e}")
            raise AssertionError(f"{name}: was not refused")

        def png(w, h):
            return (b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR"
                    + struct.pack(">II", w, h) + b"\x08\x02\x00\x00\x00" + b"\x00" * 16)

        refuse("zero_w.png", png(0, 48))
        refuse("zero_h.png", png(64, 0))
        # a JPEG whose start-of-frame carries zero height (define-number-of-lines shape)
        refuse("zero_h.jpg", b"\xff\xd8\xff\xc0" + struct.pack(">H", 17) + b"\x08"
               + struct.pack(">HH", 0, 64) + b"\x03\x01\x22\x00\x02\x11\x01\x03\x11\x01")
        refuse("trunc.png", png(64, 48)[:20])
        refuse("trunc_vp8.webp", b"RIFF" + struct.pack("<I", 100) + b"WEBPVP8 " + b"\x00" * 6)
        refuse("trunc_vp8x.webp", b"RIFF" + struct.pack("<I", 100) + b"WEBPVP8X" + b"\x00" * 8)
        return "zero dimensions refused; truncated headers refuse with ValueError"
    finally:
        shutil.rmtree(d, ignore_errors=True)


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
