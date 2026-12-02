"""Download the public datasets (or a small part of them).

URLs are the ones published in each dataset's official README. The archives are
large, so partial modes stream the archive and keep only what is asked for.
Downloads are untrusted: archives are extracted with tarfile's ``data`` filter.
"""

from __future__ import annotations

import collections
import csv
import shutil
import tarfile
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

S3 = "https://fb-ctrl-oss.s3.amazonaws.com"
EMG2QWERTY_TAR = f"{S3}/emg2qwerty/emg2qwerty-data-2021-08.tar.gz"  # ~287 GiB, gzip
EMG2POSE_TAR = f"{S3}/emg2pose/emg2pose_dataset.tar"  # 431 GiB
EMG2POSE_MINI_TAR = f"{S3}/emg2pose/emg2pose_dataset_mini.tar"  # ~600 MiB, one user
EMG2POSE_METADATA = f"{S3}/emg2pose/emg2pose_metadata.csv"
NEUROMOTOR = f"{S3}/neuromotor-data/data"  # /<task>/{small_subset,full_data}.tar + _corpus.csv
# Ninapro's site could not be reached when this was written, so its per-subject zip URL
# is not hard-coded: pass the link pattern shown on ninapro.hevs.ch (DB2 page) with {n}
# for the subject number, or download the zips by hand into <root>/ninapro_db2/.
NINAPRO_HELP = (
    "Ninapro DB2: open https://ninapro.hevs.ch (DB2 page), copy the link of subject 1's zip, "
    "replace the 1 with {n}, and pass it as --url-template; or download the zips into "
    "<root>/ninapro_db2/ yourself and run this command with --unpack-only."
)

DATASETS = ["emg2pose", "emg2qwerty", "neuromotor", "ninapro_db2"]


def _open(url: str):
    return urllib.request.urlopen(url, timeout=60)


def fetch(url: str, dest: Path, log: Callable = print) -> Path:
    """Download with resume (HTTP Range) to ``dest``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=60) as r, part.open("ab" if have else "wb") as f:
        if have and r.status != 206:  # server ignored Range: start over
            f.seek(0)
            f.truncate()
        log(f"downloading {url} -> {dest}")
        shutil.copyfileobj(r, f, length=1 << 20)
    part.replace(dest)
    return dest


def extract_tar(path: Path, out: Path) -> None:
    with tarfile.open(path) as tf:
        tf.extractall(out, filter="data")


def stream_tar(url: str, out: Path, keep: Callable[[tarfile.TarInfo], bool | None],
               log: Callable = print) -> int:
    """Stream a (possibly gzipped) tar from ``url``, extracting members where
    ``keep`` returns True. Stops as soon as ``keep`` returns None."""
    out.mkdir(parents=True, exist_ok=True)
    kept = 0
    mode = "r|gz" if url.endswith(".gz") else "r|"
    with _open(url) as r, tarfile.open(fileobj=r, mode=mode) as tf:
        for m in tf:
            if not m.isfile():
                continue
            decision = keep(m)
            if decision is None:
                break
            if decision:
                tf.extract(m, out, filter="data")
                kept += 1
                log(f"  {m.name}")
    return kept


def emg2pose(root: Path, mini: bool, users: int | None, files_per_user: int, log=print) -> None:
    out = root / "emg2pose"
    if mini:
        tar = fetch(EMG2POSE_MINI_TAR, out / "emg2pose_dataset_mini.tar", log)
        extract_tar(tar, out)
        tar.unlink()
        return
    if users is None:
        log(f"streaming all of {EMG2POSE_TAR} (431 GiB) into {out}; no extra space for the archive")
        stream_tar(EMG2POSE_TAR, out, lambda m: True, log=lambda _: None)
        return
    meta = fetch(EMG2POSE_METADATA, out / "emg2pose_metadata.csv", log)
    with meta.open() as f:
        user_of = {row["filename"]: row["user"] for row in csv.DictReader(f)}
    per_user: collections.Counter = collections.Counter()

    def keep(m: tarfile.TarInfo) -> bool | None:
        if not m.name.endswith(".hdf5"):
            return False
        u = user_of.get(Path(m.name).stem)
        full = len(per_user) >= users and all(v >= files_per_user for v in per_user.values())
        if full:
            return None
        if u is None or per_user[u] >= files_per_user or (u not in per_user and len(per_user) >= users):
            return False
        per_user[u] += 1
        return True

    log(f"streaming {EMG2POSE_TAR}, keeping {files_per_user} files from each of {users} users")
    stream_tar(EMG2POSE_TAR, out / "partial", keep, log)


def emg2qwerty(root: Path, sessions: int | None, log=print) -> None:
    out = root / "emg2qwerty"
    if sessions is None:
        log(f"streaming all of {EMG2QWERTY_TAR} (287 GiB compressed) into {out}")
        stream_tar(EMG2QWERTY_TAR, out, lambda m: m.name.endswith((".hdf5", ".csv")), log=lambda _: None)
        return
    got = 0

    def keep(m: tarfile.TarInfo) -> bool | None:
        nonlocal got
        if got >= sessions:
            return None
        if m.name.endswith(".hdf5"):
            got += 1
            return True
        return m.name.endswith(".csv")

    log(f"streaming {EMG2QWERTY_TAR}, keeping the first {sessions} sessions")
    stream_tar(EMG2QWERTY_TAR, out, keep, log)


def neuromotor(root: Path, mini: bool, task: str = "discrete_gestures", log=print) -> None:
    out = root / "neuromotor" / task
    name = "small_subset" if mini else "full_data"
    fetch(f"{NEUROMOTOR}/{task}/{task}_corpus.csv", out / f"{task}_corpus.csv", log)
    tar = fetch(f"{NEUROMOTOR}/{task}/{name}.tar", out / f"{name}.tar", log)
    extract_tar(tar, out)
    tar.unlink()


def _safe_unzip(z: Path, out: Path) -> None:
    with zipfile.ZipFile(z) as zf:
        for info in zf.infolist():
            target = (out / info.filename).resolve()
            if not target.is_relative_to(out.resolve()):
                raise ValueError(f"unsafe path in {z}: {info.filename}")
        zf.extractall(out)


def ninapro_db2(root: Path, subjects: list[int], url_template: str | None,
                unpack_only: bool = False, log=print) -> None:
    out = root / "ninapro_db2"
    out.mkdir(parents=True, exist_ok=True)
    if unpack_only:
        zips = sorted(out.glob("*.zip"))
        if not zips:
            raise SystemExit(f"no zips in {out}. " + NINAPRO_HELP)
        for z in zips:
            log(f"unpacking {z}")
            _safe_unzip(z, out)
        return
    if not url_template or "{n}" not in url_template:
        raise SystemExit(NINAPRO_HELP)
    for n in subjects:
        z = fetch(url_template.format(n=n), out / f"DB2_s{n}.zip", log)
        _safe_unzip(z, out)
        z.unlink()


def download(name: str, root: str | Path, mini: bool = False, sessions: int | None = None,
             users: int | None = None, files_per_user: int = 10, subjects: list[int] | None = None,
             url_template: str | None = None, unpack_only: bool = False, log=print) -> None:
    root = Path(root)
    if name == "emg2pose":
        emg2pose(root, mini, users, files_per_user, log)
    elif name == "emg2qwerty":
        emg2qwerty(root, sessions, log)
    elif name == "neuromotor":
        neuromotor(root, mini, log=log)
    elif name == "ninapro_db2":
        ninapro_db2(root, subjects or list(range(1, 41)), url_template, unpack_only, log)
    else:
        raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")
