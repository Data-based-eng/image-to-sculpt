"""Every paid call goes through `call`: budget check, request id written to case.json BEFORE waiting, raw result
saved next to the files it produced. FAL_KEY is read from the environment by fal_client and never printed.

Spending is opt-in per invocation. The presence of FAL_KEY alone authorises nothing:
a command must pass --allow-spend (which calls `enable_spend` for that process only;
the opt-in is kept in memory and is never written to case.json or any file), and an
optional --spend-limit clamps the effective budget to the smaller of the case budget
and the operator's limit. Uploads are gated the same way as calls, and callers check
the budget for their planned calls BEFORE the first upload.

Endpoints (fal.ai):
  google/nano-banana-2.1/edit   new views of the same subject; drawing -> 3D render restyle
  fal-ai/nano-banana-pro        an input image from a text idea
  fal-ai/birefnet/v2            subject mask
  fal-ai/sam-3-1/image          a mask from a text prompt (pick one subject in a busy image; part masks)
  fal-ai/moge-3                 metric point cloud + intrinsics of the photo (depth and focal length)
  fal-ai/marigold-v2            normal maps (camera frame), the main shape signal
"""
import json
import math
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

# estimated USD per call, for the budget guard (check the fal dashboard for exact billing)
PRICE = {"google/nano-banana-2.1/edit": 0.15, "fal-ai/nano-banana-pro": 0.15, "fal-ai/birefnet/v2": 0.005,
         "fal-ai/sam-3-1/image": 0.01, "fal-ai/moge-3": 0.02, "fal-ai/marigold-v2": 0.03}

DOWNLOAD_TIMEOUT = 30
MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024
# Only the result hosts this code actually receives URLs for: fal's own domains and
# fal's Google Cloud Storage bucket host. Broad suffixes such as googleapis.com and
# googleusercontent.com (which cover arbitrary user content) are NOT allowed.
ALLOWED_DOWNLOAD_HOST_SUFFIXES = ("fal.ai", "fal.media", "fal.run", "fal.cloud")
# storage.googleapis.com is kept as a whole host, deliberately: fal serves some
# result files (for example MoGe point clouds) from its own buckets on this shared
# Google Cloud Storage host, and the bucket names are fal-controlled and not
# documented, so narrowing by bucket or path prefix would be a guess that can break
# real result downloads. The exposure is bounded by everything around it: a URL is
# only ever downloaded when it arrives in the response to a request this process
# submitted, it must be https, every redirect target is re-checked before it is
# followed, and the download is size-capped at 64 MB.
ALLOWED_DOWNLOAD_HOSTS_EXACT = ("storage.googleapis.com",)


class BudgetError(RuntimeError):
    pass


class SpendNotAllowed(RuntimeError):
    pass


# ------------------------------------------------------------------ per-invocation spend opt-in
_SPEND = {"allowed": False, "limit": None}


def enable_spend(limit=None):
    """Opt this invocation (this process only) in to fal spending.

    `limit` is the operator budget clamp for this invocation: the effective budget is
    the smaller of the case budget and this limit. Nothing here is persisted.
    """
    if limit is not None:
        if (not isinstance(limit, (int, float)) or isinstance(limit, bool)
                or not math.isfinite(float(limit)) or float(limit) < 0):
            raise ValueError("spend limit must be a finite number >= 0")
        _SPEND["limit"] = float(limit)
    _SPEND["allowed"] = True


def spend_allowed():
    return bool(_SPEND["allowed"])


def spend_limit():
    return _SPEND["limit"]


def require_spend(purpose):
    if not _SPEND["allowed"]:
        raise SpendNotAllowed(
            f"fal spending is not enabled for this invocation, so {purpose} was not done. "
            "FAL_KEY being set is not enough: pass --allow-spend (and optionally "
            "--spend-limit USD) to the command to opt in for that run only.")


def effective_budget(case):
    budget = float(case.cfg.get("settings", {}).get("budget_usd", 4.0))
    if _SPEND["limit"] is not None:
        budget = min(budget, _SPEND["limit"])
    return budget


def check_budget(case, est, purpose):
    """Budget check that callers run BEFORE any upload for a planned spend."""
    require_spend(purpose)
    budget = effective_budget(case)
    if case.fal_spent() + est > budget + 1e-9:
        raise BudgetError(f"fal budget ${budget:.2f} would be exceeded by {purpose} (${case.fal_spent():.2f} "
                          f"spent, est. ${est:.2f}). The effective budget is the smaller of the case "
                          "budget and this invocation's --spend-limit.")


def have_key():
    return bool(os.environ.get("FAL_KEY") or os.environ.get("FAL_KEY_ID"))


def online():
    """True only when a key is present AND this invocation opted in to spending."""
    return have_key() and spend_allowed()


def _client():
    try:
        import fal_client
    except ImportError as e:
        raise SystemExit("fal-client is not installed: pip install fal-client") from e
    if not have_key():
        raise SystemExit("FAL_KEY is not set: export it (it is never printed or written to files)")
    return fal_client


def upload(path, case=None, purpose="upload"):
    """Upload a file to fal. Gated like a call: opt-in first, and, when the case is
    known, the budget for the planned spend is checked before anything is sent."""
    require_spend(purpose)
    if case is not None:
        # uploads themselves are not billed, but they only ever happen as the first
        # step of a billed call; refuse them when the case is already over budget
        if case.fal_spent() > effective_budget(case) + 1e-9:
            raise BudgetError("fal budget already exceeded; refusing to upload")
    return _client().upload_file(path)


def _host_allowed(host):
    host = (host or "").lower()
    return host in ALLOWED_DOWNLOAD_HOSTS_EXACT or any(
        host == s or host.endswith("." + s) for s in ALLOWED_DOWNLOAD_HOST_SUFFIXES)


def _check_download_url(url):
    u = urllib.parse.urlparse(str(url))
    if u.scheme != "https":
        raise ValueError(f"refusing to download a non-https link: {str(url)[:80]}")
    if not _host_allowed(u.hostname):
        raise ValueError(f"refusing to download from a host that is not on the allowlist: {u.hostname}")
    return u


class _CheckedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every redirect target BEFORE it is followed: an https download must
    never downgrade to http, and must never redirect to a non-allowlisted host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_download_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_CheckedRedirectHandler)


def download(url, path, tries=3, max_bytes=MAX_DOWNLOAD_BYTES, timeout=DOWNLOAD_TIMEOUT):
    """Fetch a result file: https only (redirects re-checked), host allowlist, timeout,
    size cap, atomic replace."""
    _check_download_url(url)
    for k in range(tries):
        try:
            req = urllib.request.Request(str(url), headers={"User-Agent": "image-to-sculpt"})
            with _OPENER.open(req, timeout=timeout) as resp:
                # final URL after redirects: scheme and host must still pass
                _check_download_url(resp.geturl())
                length = resp.headers.get("Content-Length")
                if length is not None and int(length) > max_bytes:
                    raise ValueError(f"download is too large: {length} bytes (limit {max_bytes})")
                d = os.path.dirname(os.path.abspath(path))
                os.makedirs(d, exist_ok=True)
                fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp-download-")
                total = 0
                try:
                    with os.fdopen(fd, "wb") as f:
                        while True:
                            chunk = resp.read(1 << 20)
                            if not chunk:
                                break
                            total += len(chunk)
                            if total > max_bytes:
                                raise ValueError(f"download exceeded the size limit of {max_bytes} bytes")
                            f.write(chunk)
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(tmp, path)
                except BaseException:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass
                    raise
            return path
        except ValueError:
            raise
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def scrub(obj):
    """Remove signed / credential-bearing URLs before anything is written to disk.

    Keys that name a URL and any string value that is an http(s) URL are replaced;
    the file the URL pointed at is downloaded separately and kept locally.
    """
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if "url" in str(k).lower() or "token" in str(k).lower() or "key" in str(k).lower():
                out[k] = "<redacted>"
            else:
                out[k] = scrub(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [scrub(v) for v in obj]
    if isinstance(obj, str) and obj.startswith(("http://", "https://")):
        return "<redacted-url>"
    return obj


def _atomic_json(path, obj):
    from .case import atomic_write_json
    atomic_write_json(path, obj)


def call(case, endpoint, args, purpose, raw_json=None, lock=None):
    """submit, record the request id, then wait for the result (never a blind resubmit).

    Requires this invocation's spend opt-in; the budget checked here is the effective
    budget (case budget clamped by --spend-limit when given).
    """
    if hasattr(case, "validate"):
        case.validate()
    require_spend(purpose)
    fc = _client()
    est = PRICE.get(endpoint, 0.05)
    if lock:
        lock.acquire()
    try:
        check_budget(case, est, purpose)
        h = fc.submit(endpoint, arguments=args)
        entry = {"endpoint": endpoint, "request_id": h.request_id, "purpose": purpose, "est_usd": est,
                 "submitted": time.strftime("%Y-%m-%dT%H:%M:%S")}
        case.cfg.setdefault("fal", []).append(entry)
        case.save()
    finally:
        if lock:
            lock.release()
    r = h.get()
    if raw_json:
        _atomic_json(raw_json, {"endpoint": endpoint, "request_id": entry["request_id"],
                                "arguments": scrub({k: v for k, v in args.items()
                                                    if k not in ("image_url", "image_urls")}),
                                "result": scrub(r)})
    return r
