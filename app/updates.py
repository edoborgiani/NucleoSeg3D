"""Is there a newer app on GitHub?

A packaged app carries ``app/_build_info.json`` (written by the build
workflow): the repository and the commit it was built from. At start-up the
app compares that commit with the newest release of the repository
(`check_for_update`):

- the release changes the app's **code** (`CODE_PATHS`): the app shows a
  notice with a link to the release (download it again);
- the release only adds or changes **settings files** (``settings/*.json``):
  no notice; the log names the files, to copy into the settings folder
  (`app.pipeline.user_settings_dir`), where the app picks them up without
  being updated;
- anything else (notebooks, documentation, validation): nothing.

Nothing is sent but the two GitHub API requests (no user data). A run from
source has no build info and is not checked (update it with ``git pull``).
Any network problem is ignored.
"""

from __future__ import annotations

import json
from pathlib import Path

BUILD_INFO = Path(__file__).resolve().parent / "_build_info.json"
API = "https://api.github.com"

# Changes here need a new build of the app.
CODE_PATHS = ("app/", "helpers/", "packaging/", "install/requirements-app.txt",
              "install/overrides.txt")
SETTINGS_PREFIX = "settings/"


def build_info():
    """``{"repository", "commit", "version"}`` of a packaged app, else None."""
    try:
        info = json.loads(BUILD_INFO.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not info.get("repository") or not info.get("commit"):
        return None
    return info


def _get(url, timeout):
    from urllib.request import Request, urlopen

    request = Request(url, headers={"Accept": "application/vnd.github+json",
                                    "User-Agent": "NucleoSeg3D-app"})
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def classify_changes(filenames):
    """``'code'`` if any file is app code, ``'settings'`` if only settings
    files changed (among the files that matter), else None. Returns
    ``(kind, settings_files)``."""
    code = [f for f in filenames if f.startswith(CODE_PATHS)]
    settings = [f for f in filenames if f.startswith(SETTINGS_PREFIX) and f.endswith(".json")]
    if code:
        return "code", settings
    if settings:
        return "settings", settings
    return None, []


def check_for_update(info, timeout=8.0):
    """Compare the build with the newest release (pre-releases included).

    Returns None (up to date, or the check failed) or a dict: ``kind``
    ('code' or 'settings'), ``tag``, ``url`` (the release page),
    ``settings_files`` (``{name: download url}``)."""
    repo = info["repository"]
    try:
        releases = _get(f"{API}/repos/{repo}/releases?per_page=10", timeout)
        releases = [r for r in releases if not r.get("draft")]
        if not releases:
            return None
        latest = max(releases, key=lambda r: r.get("published_at") or r.get("created_at") or "")
        tag = latest["tag_name"]
        compare = _get(f"{API}/repos/{repo}/compare/{info['commit']}...{tag}", timeout)
    except Exception:  # noqa: BLE001 - offline, rate limit, private repository...
        return None
    if compare.get("status") not in ("ahead", "diverged") or not compare.get("ahead_by"):
        return None
    files = [f["filename"] for f in compare.get("files") or []
             if f.get("status") != "removed"]
    kind, settings = classify_changes(files)
    if kind is None:
        return None
    return {"kind": kind, "tag": tag, "url": latest.get("html_url"),
            "settings_files": {Path(f).name: f"https://raw.githubusercontent.com/{repo}/{tag}/{f}"
                               for f in settings}}
