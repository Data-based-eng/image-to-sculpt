"""A case: one input image and everything derived from it, in one folder.

  case.json        input facts, subject, working size, front camera, centre, symmetry, views, fal ledger, status
  CONTRACT.md      what this sculpt is judged against (from templates/)
  input/           the original file, untouched (sha256 in case.json)
  ref/             front.png (the input padded to a generator aspect ratio, working size), front.npz (mask,
                   depth, ncam, K), raw fal outputs
  views/           <name>.png, <name>_mask.png, <name>_normals.png (generated or imported views), raw/
  parts/           <label>.png front-image region masks (SAM-3 text prompts or boxes) for focus/cut/smooth
  build/           steps/NNNN_<label>.npz (every recorded state), log.jsonl, field.npz, mesh.npz
  checks/          map sheets, metrics json, the per-pass chart
  blender/         sculpt.blend, frames/
  out/             timelapse.mp4, turntable.mp4, sculpt.glb/.obj/.stl, views.png, REPORT.md, index.html
"""
import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
import tempfile

import numpy as np
from PIL import Image

from . import geom as G

MAX_IMAGE_PIXELS = 40_000_000
MAX_IMAGE_BYTES = 50 * 1024 * 1024
MAX_NPZ_BYTES = 256 * 1024 * 1024
MAX_NPZ_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
MAX_LONG_SIDE = 4096
MAX_GRID_RES = 1024
MAX_VOXELS = 64_000_000
ALLOWED_IMAGE_FORMATS = ("PNG", "JPEG", "WEBP")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_+\-.]*$")
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


def open_image_checked(path, what="image"):
    """The one format-checked image opener for case-internal files.

    Every image a case opens (front, views, masks, normals, downloaded results,
    rendered frames) goes through here, so the PNG / JPEG / WEBP allowlist and the
    pixel cap apply on every path, not only at input time. The format comparison
    is case-insensitive.
    """
    im = Image.open(path)
    if (im.format or "").upper() not in ALLOWED_IMAGE_FORMATS:
        raise ValueError(f"{what} format {im.format!r} is not allowed; use one of {ALLOWED_IMAGE_FORMATS}")
    if im.size[0] * im.size[1] > MAX_IMAGE_PIXELS:
        raise ValueError(f"{what} has too many pixels: {im.size[0]}x{im.size[1]} (limit {MAX_IMAGE_PIXELS})")
    return im


def check_voxel_total(shape, what="voxel grid"):
    """Voxel-total cap computed with unbounded Python integer arithmetic.

    numpy's fixed-width product can overflow on extreme dimensions and wrap to a
    small or negative number, slipping past the cap and failing later as an
    unclean memory error. Python integers cannot overflow, and the running total
    is checked after every dimension, so the refusal is clean and early.
    """
    total = 1
    for d in shape:
        total *= int(d)
        if total > MAX_VOXELS:
            raise ValueError(f"{what} would be more than {MAX_VOXELS} voxels "
                             f"(dimensions {[int(x) for x in shape]}); lower settings.hull_res / res")
    return total


def check_npz_uncompressed(path, cap=MAX_NPZ_UNCOMPRESSED_BYTES):
    """Cap the UNCOMPRESSED size of an .npz before np.load decompresses it.

    A small compressed file can expand to gigabytes (a zip bomb); the member sizes
    recorded in the zip directory give the true uncompressed total up front.
    """
    import zipfile
    try:
        with zipfile.ZipFile(path) as z:
            total = sum(info.file_size for info in z.infolist())
    except (zipfile.BadZipFile, OSError):
        return  # not a zip npz: np.load will report the problem itself
    if total > cap:
        raise ValueError(f"npz {path} expands to {total} bytes uncompressed (limit {cap})")

ASPECTS = {"21:9": 21 / 9, "16:9": 16 / 9, "3:2": 1.5, "4:3": 4 / 3, "5:4": 1.25, "1:1": 1.0, "4:5": 0.8,
           "3:4": 0.75, "2:3": 2 / 3, "9:16": 9 / 16}
SKILL = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEMPLATES = os.path.join(SKILL, "templates")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def safe_label(s):
    """a region / part name safe to use as a file name: lowercase letters, digits and underscores only"""
    out = re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")
    if not out:
        raise SystemExit(f"invalid name {s!r}: use letters and digits")
    return out


def validate_name(name, what="name"):
    """A single path component used inside a case: no separators, no parent references, no absolute form."""
    s = str(name)
    if (not s or s in (".", "..") or ".." in s or "/" in s or "\\" in s or "\x00" in s
            or os.path.isabs(s) or not _NAME_RE.match(s) or s.endswith(".")):
        raise ValueError(f"invalid {what} {name!r}: use letters, digits, '_', '+', '-' and single dots only")
    return s


def validate_tag(tag):
    return validate_name(tag, "tag")


def atomic_write_json(path, obj):
    """Write JSON atomically: temporary file in the same folder (mkstemp), flush, then replace."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_text(path, text):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp-", suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def check_file_size(path, cap, what="file"):
    try:
        n = os.path.getsize(path)
    except OSError:
        return
    if n > cap:
        raise ValueError(f"{what} {path} is too large: {n} bytes (limit {cap})")


def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _savez_atomic(path, **arrays):
    """Save an .npz atomically: mkstemp file in the same folder, then replace."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp-", suffix=".npz")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


class Case:
    def __init__(self, path):
        self.root = os.path.realpath(os.path.abspath(path))
        self.cfg_path = os.path.join(self.root, "case.json")
        if not os.path.isfile(self.cfg_path):
            raise SystemExit(f"no case at {self.root} (run: i2s.py new {path} --input IMAGE)")
        check_file_size(self.cfg_path, 16 * 1024 * 1024, "case.json")
        with open(self.cfg_path) as f:
            self.cfg = json.load(f)
        self.validate()
        self._front = None

    def validate(self):
        """Validate case.json before any upload, spend, or file access derived from it.

        A case folder can be supplied by someone else; its JSON must not be able to steer
        paths outside the case, inflate the budget, or declare absurd sizes.
        """
        cfg = self.cfg
        if not isinstance(cfg, dict):
            raise ValueError("case.json: top level must be an object")
        work = cfg.get("work")
        if not isinstance(work, dict) or not isinstance(work.get("size"), (list, tuple)) or len(work["size"]) != 2:
            raise ValueError("case.json: work.size must be [width, height]")
        for v in work["size"]:
            if not isinstance(v, int) or isinstance(v, bool) or not (8 <= v <= MAX_LONG_SIDE):
                raise ValueError(f"case.json: work.size values must be integers in [8, {MAX_LONG_SIDE}]")
        if work.get("aspect") is not None and work["aspect"] not in ASPECTS:
            raise ValueError("case.json: work.aspect is not a known aspect ratio")
        settings = cfg.get("settings") or {}
        if not isinstance(settings, dict):
            raise ValueError("case.json: settings must be an object")
        budget = settings.get("budget_usd", 4.0)
        if not _is_number(budget) or not (0 <= float(budget) <= 1000):
            raise ValueError("case.json: settings.budget_usd must be a finite number in [0, 1000]")
        for key in ("res", "hull_res"):
            if key in settings and (not isinstance(settings[key], int) or isinstance(settings[key], bool)
                                    or not (1 <= settings[key] <= MAX_GRID_RES)):
                raise ValueError(f"case.json: settings.{key} must be an integer in [1, {MAX_GRID_RES}]; "
                                 f"the voxel-total cap of {MAX_VOXELS} is also enforced when a grid is built")
        if "generate_views" in settings and not isinstance(settings["generate_views"], bool):
            raise ValueError("case.json: settings.generate_views must be true or false")
        if "view_set" in settings and settings["view_set"] not in ("minimal", "standard", "full"):
            raise ValueError("case.json: settings.view_set must be 'minimal', 'standard' or 'full'")
        if "fit_scale" in settings and (not _is_number(settings["fit_scale"])
                                        or not (0 < float(settings["fit_scale"]) <= 4)):
            raise ValueError("case.json: settings.fit_scale must be a finite number in (0, 4]")
        if "symmetry" in settings and settings["symmetry"] not in ("auto", "on", "off"):
            raise ValueError("case.json: settings.symmetry must be 'auto', 'on' or 'off'")
        if "plan" in settings and settings["plan"] is not None:
            plan = settings["plan"]
            if not isinstance(plan, list) or len(plan) > 64:
                raise ValueError("case.json: settings.plan must be a list of at most 64 steps")
            fit_stages = ("forms", "surface", "detail", "polish", "focus")
            for step in plan:
                if (not isinstance(step, (list, tuple)) or len(step) != 2
                        or step[0] not in ("fit", "cut", "smooth")):
                    raise ValueError("case.json: settings.plan steps must be [operation, argument] "
                                     "with operation 'fit', 'cut' or 'smooth'")
                op, arg = step
                if op == "fit" and arg not in fit_stages:
                    raise ValueError(f"case.json: settings.plan fit argument must be one of {fit_stages}")
                if op == "cut" and arg not in ("front", "all", None):
                    raise ValueError("case.json: settings.plan cut argument must be 'front', 'all' or null")
                if op == "smooth" and arg is not None:
                    raise ValueError("case.json: settings.plan smooth argument must be null")
        views = cfg.get("views") or {}
        if not isinstance(views, dict):
            raise ValueError("case.json: views must be an object")
        for name, v in views.items():
            validate_name(name, "view name")
            if not isinstance(v, dict):
                raise ValueError(f"case.json: view {name!r} must be an object")
            if v.get("role") is not None and v["role"] not in ("train", "holdout", "rejected"):
                raise ValueError(f"case.json: view {name!r} has an unknown role")
            for src in ("requested", "params"):
                d = v.get(src)
                if d is not None:
                    if not isinstance(d, dict):
                        raise ValueError(f"case.json: view {name!r}.{src} must be an object")
                    for kk, vv in d.items():
                        if vv is not None and not _is_number(vv):
                            raise ValueError(f"case.json: view {name!r}.{src}.{kk} must be a finite number")
        fal = cfg.get("fal") or []
        if not isinstance(fal, list):
            raise ValueError("case.json: fal must be a list")
        for e in fal:
            if not isinstance(e, dict) or not _is_number(e.get("est_usd", 0.0)) or float(e.get("est_usd", 0.0)) < 0:
                raise ValueError("case.json: fal ledger entries must have a finite non-negative est_usd")
        front = cfg.get("front")
        if front is not None:
            if not isinstance(front, dict):
                raise ValueError("case.json: front must be an object")
            for key in ("K", "center"):
                if key in front:
                    vals = front[key]
                    if (not isinstance(vals, (list, tuple)) or len(vals) not in (3, 4)
                            or not all(_is_number(x) for x in vals)):
                        raise ValueError(f"case.json: front.{key} must be 3 or 4 finite numbers")
        inp = cfg.get("input")
        if isinstance(inp, dict) and inp.get("file"):
            # the recorded input file must stay inside the case
            self.p(*str(inp["file"]).replace("\\", "/").split("/"))
        return cfg

    # -------------------------------------------------------------- paths / persistence
    def p(self, *parts, mk=False):
        """Join parts onto the case root, refusing anything that escapes it.

        Every component is validated, and the resolved (real) path must stay inside the
        resolved root, so a symlinked subdirectory cannot redirect a write or delete
        outside the case.
        """
        for part in parts:
            s = str(part)
            if s in ("", "."):
                continue
            if os.path.isabs(s) or "\x00" in s:
                raise ValueError(f"invalid case path component {part!r}")
            for comp in s.replace("\\", "/").split("/"):
                if comp in ("", "."):
                    continue
                if comp == "..":
                    raise ValueError(f"invalid case path component {part!r}")
                # '*' is allowed only as a glob pattern component for reads;
                # spaces are allowed in ordinary file names, separators and '..' are not
                cleaned = comp.replace("*", "x")
                if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_+\-. ]*$", cleaned) or cleaned.endswith("."):
                    raise ValueError(f"invalid case path component {part!r}")
        path = os.path.join(self.root, *parts)
        real = os.path.realpath(path)
        if os.path.commonpath([real, self.root]) != self.root:
            raise ValueError(f"case path escapes its root: {path!r}")
        if mk:
            target = os.path.dirname(path) if os.path.splitext(path)[1] else path
            os.makedirs(target, exist_ok=True)
            real_target = os.path.realpath(target)
            if os.path.commonpath([real_target, self.root]) != self.root:
                raise ValueError(f"case path escapes its root: {path!r}")
        return path

    def save(self):
        self.validate()
        atomic_write_json(self.cfg_path, self.cfg)

    def status(self, key, value=True):
        self.cfg.setdefault("status", {})[key] = value if value is not True else now()
        self.save()

    @property
    def size(self):
        return tuple(self.cfg["work"]["size"])  # (W, H)

    @property
    def subject(self):
        return self.cfg.get("subject") or "subject"

    # -------------------------------------------------------------- front + cameras
    def front(self):
        if self._front is None:
            path = self.p("ref", "front.npz")
            check_file_size(path, MAX_NPZ_BYTES, "front.npz")
            check_npz_uncompressed(path)
            self._front = dict(np.load(path))
        return self._front

    @property
    def K(self):
        return tuple(self.cfg["front"]["K"])

    @property
    def center(self):
        return np.array(self.cfg["front"]["center"], float)

    def cam(self, name, scale=1.0):
        params = {"az": 0, "el": 0, "s": 1, "du": 0, "dv": 0}
        if name != "front":
            v = self.cfg["views"][name]
            req = v.get("requested") or {}
            params = v.get("params") or dict(params, az=req.get("az") or 0, el=req.get("el") or 0)
        return G.scale_cam(G.make_cam(params, self.center, self.K), scale)

    def views(self, roles=("train",)):
        return [n for n, v in self.cfg.get("views", {}).items() if v.get("role") in roles]

    # -------------------------------------------------------------- build record
    def steps_dir(self):
        return self.p("build", "steps", mk=True)

    def n_steps(self):
        d = self.steps_dir()
        return len([f for f in os.listdir(d) if f.endswith(".npz")])

    def write_step(self, V, Fc, label, op, info=None):
        """record one state of the sculpt (every op the timelapse and the Blender replay show)"""
        k = self.n_steps()
        slug = "".join(c if c.isalnum() or c in "-+" else "_" for c in label)[:48] or "step"
        path = self.p("build", "steps", f"{k:04d}_{slug}.npz")
        _savez_atomic(path, verts=V.astype(np.float32), faces=Fc.astype(np.int32), label=label, op=op,
                        info=json.dumps(info or {}))
        self.log({"step": k, "op": op, "label": label, "verts": int(len(V)), **(info or {})})
        return path

    def log(self, entry):
        entry = {"t": now(), **entry}
        with open(self.p("build", "log.jsonl", mk=True), "a") as f:
            f.write(json.dumps(entry) + "\n")

    def read_log(self):
        p = self.p("build", "log.jsonl")
        return [json.loads(x) for x in open(p)] if os.path.exists(p) else []

    def mesh(self):
        path = self.p("build", "mesh.npz")
        check_file_size(path, MAX_NPZ_BYTES, "mesh.npz")
        check_npz_uncompressed(path)
        z = np.load(path)
        return z["verts"].astype(float), z["faces"].astype(np.int64)

    def save_mesh(self, V, Fc):
        _savez_atomic(self.p("build", "mesh.npz", mk=True), verts=V.astype(np.float32),
                      faces=Fc.astype(np.int32))

    # -------------------------------------------------------------- fal ledger
    def fal_spent(self):
        return float(sum(e.get("est_usd", 0.0) for e in self.cfg.get("fal", [])))


def nearest_aspect(w, h):
    r = w / h
    return min(ASPECTS.items(), key=lambda kv: abs(np.log(kv[1] / r)))


def border_colour(a):
    b = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    return tuple(int(x) for x in np.median(b, 0))


def normalise_input(src, long_side=1024):
    """-> (RGB image padded to the nearest generator aspect ratio and resized to the working size, alpha mask or
    None, aspect name, pad box). Padding keeps the subject's pixels unscaled relative to each other, so every
    generated view can share the front camera's intrinsics."""
    if not (1 <= int(long_side) <= MAX_LONG_SIDE):
        raise ValueError(f"long_side must be in [1, {MAX_LONG_SIDE}]")
    check_file_size(src, MAX_IMAGE_BYTES, "input image")
    im = open_image_checked(src, "input image")
    im.load()
    alpha = None
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        a = np.asarray(im)[..., 3]
        if (a < 250).mean() > 0.02:  # a real cut-out
            alpha = a
        bg = Image.new("RGBA", im.size, (208, 208, 210, 255))
        im = Image.alpha_composite(bg, im)
    im = im.convert("RGB")
    w, h = im.size
    name, r = nearest_aspect(w, h)
    if w / h < r:
        W0, H0 = int(round(h * r)), h
    else:
        W0, H0 = w, int(round(w / r))
    arr = np.asarray(im)
    canvas = np.empty((H0, W0, 3), np.uint8)
    canvas[:] = border_colour(arr)
    x0, y0 = (W0 - w) // 2, (H0 - h) // 2
    canvas[y0:y0 + h, x0:x0 + w] = arr
    sc = long_side / max(W0, H0)
    W, H = int(round(W0 * sc / 8)) * 8, int(round(H0 * sc / 8)) * 8
    out = Image.fromarray(canvas).resize((W, H), Image.LANCZOS)
    am = None
    if alpha is not None:
        A = np.zeros((H0, W0), np.uint8)
        A[y0:y0 + h, x0:x0 + w] = alpha
        am = np.asarray(Image.fromarray(A).resize((W, H), Image.BILINEAR)) > 127
    return out, am, name, [x0, y0, w, h, W0, H0]


def new_case(path, image, subject=None, kind="auto", long_side=1024, budget=4.0):
    root = os.path.realpath(os.path.abspath(path))
    if not _is_number(budget) or not (0 <= float(budget) <= 1000):
        raise ValueError("budget must be a finite number in [0, 1000]")
    base = os.path.basename(str(image))
    if not base or base in (".", ".."):
        raise ValueError(f"invalid input image name {image!r}")
    if os.path.exists(os.path.join(root, "case.json")):
        raise SystemExit(f"{root} already has a case.json; pick a new folder")

    def inside(path, what="path"):
        """Same realpath containment as Case.p, for case creation: a pre-seeded
        symlinked subdirectory (for example ref -> /somewhere/else) must not let a
        creation write land outside the new case root."""
        real = os.path.realpath(path)
        if os.path.commonpath([real, root]) != root:
            raise ValueError(f"new case {what} escapes the case root: {path!r} resolves to {real!r}")
        return path

    for d in ("input", "ref/raw", "views/raw", "parts", "build/steps", "checks", "blender/frames", "out"):
        target = os.path.join(root, d)
        # check BEFORE creating or writing through the path, and again after
        inside(target, "directory")
        os.makedirs(target, exist_ok=True)
        inside(target, "directory")
    dst = inside(os.path.join(root, "input", base), "input destination")
    shutil.copy2(image, dst)
    img, alpha, aspect, pad = normalise_input(dst, long_side)
    img.save(inside(os.path.join(root, "ref", "front.png"), "front image"))
    if alpha is not None:
        Image.fromarray(alpha.astype(np.uint8) * 255).save(
            inside(os.path.join(root, "ref", "alpha_mask.png"), "alpha mask"))
    W, H = img.size
    src = open_image_checked(dst, "input image")
    cfg = {
        "version": 1,
        "created": now(),
        "input": {"file": os.path.relpath(dst, root), "sha256": sha256(dst), "size": list(src.size),
                  "mode": src.mode, "kind": kind, "has_alpha_cutout": alpha is not None},
        "subject": subject or "",
        "work": {"size": [W, H], "aspect": aspect, "pad_box": pad},
        "settings": {"res": 400, "hull_res": 160, "budget_usd": budget},
        "views": {},
        "fal": [],
        "status": {"new": now()},
    }
    atomic_write_json(inside(os.path.join(root, "case.json"), "case.json"), cfg)
    for t in ("CONTRACT.md", "acceptance.json"):
        s = os.path.join(TEMPLATES, t)
        if os.path.exists(s):
            txt = open(s).read().replace("{{SUBJECT}}", subject or "the subject").replace(
                "{{INPUT}}", os.path.basename(image)).replace("{{SHA256}}", cfg["input"]["sha256"])
            atomic_write_text(inside(os.path.join(root, t), "template output"), txt)
    return Case(root)
