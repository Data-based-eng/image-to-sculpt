"""Every paid call goes through `call`: budget check, request id written to case.json BEFORE waiting, raw result
saved next to the files it produced. FAL_KEY is read from the environment by fal_client and never printed.

Endpoints (fal.ai):
  google/nano-banana-2.1/edit   new views of the same subject; drawing -> 3D render restyle
  fal-ai/nano-banana-pro        an input image from a text idea
  fal-ai/birefnet/v2            subject mask
  fal-ai/sam-3-1/image          a mask from a text prompt (pick one subject in a busy image; part masks)
  fal-ai/moge-3                 metric point cloud + intrinsics of the photo (depth and focal length)
  fal-ai/marigold-v2            normal maps (camera frame), the main shape signal
"""
import json
import os
import tempfile
import time
import urllib.parse
import urllib.request

# estimated USD per call, for the budget guard (check the fal dashboard for exact billing)
PRICE = {"google/nano-banana-2.1/edit": 0.15, "fal-ai/nano-banana-pro": 0.15, "fal-ai/birefnet/v2": 0.005,
         "fal-ai/sam-3-1/image": 0.01, "fal-ai/moge-3": 0.02, "fal-ai/marigold-v2": 0.03}

DOWNLOAD_TIMEOUT = 30
MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024
# Only result hosts fal and its storage backends use. A result URL pointing anywhere
# else is refused, so a compromised or spoofed response cannot pull arbitrary files.
ALLOWED_DOWNLOAD_HOST_SUFFIXES = ("fal.ai", "fal.media", "fal.run", "fal.cloud",
                                  "storage.googleapis.com", "googleapis.com", "googleusercontent.com")


class BudgetError(RuntimeError):
    pass


def have_key():
    return bool(os.environ.get("FAL_KEY") or os.environ.get("FAL_KEY_ID"))


def _client():
    try:
        import fal_client
    except ImportError as e:
        raise SystemExit("fal-client is not installed: pip install fal-client") from e
    if not have_key():
        raise SystemExit("FAL_KEY is not set: export it (it is never printed or written to files)")
    return fal_client


def upload(path):
    return _client().upload_file(path)


def _check_download_url(url):
    u = urllib.parse.urlparse(str(url))
    if u.scheme != "https":
        raise ValueError(f"refusing to download a non-https link: {str(url)[:80]}")
    host = (u.hostname or "").lower()
    if not any(host == s or host.endswith("." + s) for s in ALLOWED_DOWNLOAD_HOST_SUFFIXES):
        raise ValueError(f"refusing to download from a host that is not on the allowlist: {host}")
    return u


def download(url, path, tries=3, max_bytes=MAX_DOWNLOAD_BYTES, timeout=DOWNLOAD_TIMEOUT):
    """Fetch a result file: https only, host allowlist, timeout, size cap, atomic replace."""
    _check_download_url(url)
    for k in range(tries):
        try:
            req = urllib.request.Request(str(url), headers={"User-Agent": "image-to-sculpt"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                final_host = (urllib.parse.urlparse(resp.geturl()).hostname or "").lower()
                if not any(final_host == s or final_host.endswith("." + s)
                           for s in ALLOWED_DOWNLOAD_HOST_SUFFIXES):
                    raise ValueError(f"download redirected to a host that is not on the allowlist: {final_host}")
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
    """submit, record the request id, then wait for the result (never a blind resubmit)"""
    if hasattr(case, "validate"):
        case.validate()
    fc = _client()
    est = PRICE.get(endpoint, 0.05)
    if lock:
        lock.acquire()
    try:
        budget = float(case.cfg.get("settings", {}).get("budget_usd", 4.0))
        if case.fal_spent() + est > budget + 1e-9:
            raise BudgetError(f"fal budget ${budget:.2f} would be exceeded by {purpose} (${case.fal_spent():.2f} "
                              f"spent, est. ${est:.2f}). Raise settings.budget_usd in case.json if intended.")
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
