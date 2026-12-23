"""Verify and safely stage manually downloaded Mendeley Data archives for RiceLens v3.

Does NOT make network requests or bypass Cloudflare/access controls. Expects local files
downloaded manually in a standard web browser from the official DOI pages:
  - Zafar et al. (10.17632/jcgmmpbv6g.1): Rice Grain Dataset.zip
  - P. Sethy    (10.17632/c5y6gjwdzh.1): Milled Rice Dataset.7z

Every archive is SHA-256 verified against the publisher checksum retrieved from the
public Mendeley Data metadata API before extraction. Both datasets are marked
`field_split_eligible: false` and `status: extracted_not_label_reviewed`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath

from acquire import SOURCES, inspect_tree, sha256, stage

VERIFIED_ARCHIVES = {
    "zafar-trays": {
        "filename": "Rice Grain Dataset.zip",
        "bytes": 1360552792,
        "sha256": "c85e586c2a7c4046a508a49dcbc6a3a15f86b1359ea2d5909db7f652e252cf3c",
        "format": "zip",
    },
    "sethy-milled": {
        "filename": "Milled Rice Dataset.7z",
        "bytes": 159586235,
        "sha256": "5bcd7098c40673b41656519d3123b4f44dd406bea6265d346af4580378e80dd5",
        "format": "7z",
    },
}


def _find_7z() -> str | None:
    for binary in ("7z", "7zz", "7za"):
        path = shutil.which(binary)
        if path:
            return path
    return None


def _validate_7z_members(binary: str, archive: Path, max_bytes: int, max_files: int) -> list[str]:
    """Inspect 7-Zip listing (`-slt`) to reject traversal, symlinks, encrypted entries, and bombs."""
    proc = subprocess.run(
        [binary, "l", "-slt", str(archive)],
        capture_output=True,
        text=True,
        check=True,
    )
    entries = []
    cur: dict[str, str] = {}
    in_body = False
    for line in proc.stdout.splitlines():
        if line.strip() == "----------":
            in_body = True
            continue
        if not in_body:
            continue
        if not line.strip():
            if cur:
                entries.append(cur)
                cur = {}
            continue
        if " = " in line:
            k, v = line.split(" = ", 1)
            cur[k.strip()] = v.strip()
    if cur:
        entries.append(cur)

    if len(entries) > max_files:
        raise ValueError(f"7z archive exceeds file-count limit ({len(entries)} > {max_files}).")

    total = 0
    seen: set[str] = set()
    paths: list[str] = []
    for e in entries:
        raw_name = e.get("Path", "").replace("\\", "/")
        p = PurePosixPath(raw_name)
        if (
            not raw_name
            or p.is_absolute()
            or PureWindowsPath(raw_name).drive
            or ".." in p.parts
            or any(":" in part or part.rstrip(" .") != part for part in p.parts)
        ):
            raise ValueError(f"Unsafe 7z archive member: {raw_name}")
        if e.get("Encrypted", "-") == "+":
            raise ValueError(f"Encrypted 7z entry is not supported: {raw_name}")
        mode = e.get("Attributes", "")
        if "l" in mode.lower():
            raise ValueError(f"Symlink entry inside 7z is not supported: {raw_name}")
        key = "/".join(p.parts).casefold()
        if key in seen:
            raise ValueError(f"Duplicate 7z archive path: {raw_name}")
        seen.add(key)
        size_s = e.get("Size", "0")
        size = int(size_s) if size_s.isdigit() else 0
        total += size
        if total > max_bytes:
            raise ValueError("7z archive exceeds expanded-size limit.")
        paths.append(raw_name)
    return paths


def stage_7z(
    source: str,
    archive: Path,
    output: Path,
    expected_sha256: str,
    *,
    max_gib: float = 30.0,
    max_files: int = 250000,
) -> dict:
    archive, output = archive.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Output exists; never overwrite imported source data: {output}")
    if not archive.is_file():
        raise ValueError(f"Archive file does not exist: {archive}")
    with archive.open("rb") as fh:
        if fh.read(6) != b"7z\xbc\xaf\x27\x1c":
            raise ValueError("File does not have a valid 7-Zip (.7z) magic signature.")

    digest = sha256(archive)
    if digest.lower() != expected_sha256.lower():
        raise ValueError(f"SHA-256 mismatch: got {digest}, expected {expected_sha256}")

    binary = _find_7z()
    if not binary:
        raise RuntimeError(
            "7-Zip CLI (`7z` / `7zz` / `7za`) is not installed. "
            "Install `p7zip-full` (Linux: `sudo apt-get install -y p7zip-full`, "
            "macOS: `brew install p7zip`, Windows: 7-Zip) and re-run."
        )

    _validate_7z_members(binary, archive, int(max_gib * 1024**3), max_files)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".acquire-7z-", dir=output.parent))
    try:
        data = tmp / "files"
        data.mkdir()
        subprocess.run([binary, "x", "-y", f"-o{data}", str(archive)], check=True, capture_output=True, text=True)
        report = inspect_tree(data, tmp / "inventory.csv")
        report.update(
            {
                "source": source,
                **SOURCES[source],
                "archive_name": archive.name,
                "archive_bytes": archive.stat().st_size,
                "archive_sha256": digest,
                "publisher_hash_supplied": True,
                "status": "extracted_not_label_reviewed",
                "field_split_eligible": False,
            }
        )
        (tmp / "source_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if output.exists():
            raise FileExistsError("Output appeared during extraction.")
        tmp.rename(output)
        return report
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


def import_manual(source: str, archive: Path, output: Path, *, verify_only: bool = False) -> dict:
    if source not in VERIFIED_ARCHIVES:
        raise ValueError(f"Unsupported manual source: {source}")
    spec = VERIFIED_ARCHIVES[source]
    archive = Path(archive).resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"Archive not found: {archive}")
    digest = sha256(archive)
    size = archive.stat().st_size
    if digest.lower() != spec["sha256"].lower():
        raise ValueError(f"SHA-256 mismatch for {source}: got {digest}, expected {spec['sha256']}")
    if verify_only:
        return {
            "source": source,
            "archive": str(archive),
            "bytes": size,
            "bytes_match_publisher": size == spec["bytes"],
            "sha256": digest,
            "sha256_verified": True,
            "extracted": False,
        }
    if spec["format"] == "zip":
        return stage(source, archive, output, expected_sha256=spec["sha256"])
    return stage_7z(source, archive, output, expected_sha256=spec["sha256"])


def main() -> None:
    p = argparse.ArgumentParser(description="Verify & stage manually downloaded Mendeley archives.")
    p.add_argument("--source", choices=sorted(VERIFIED_ARCHIVES), required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    res = import_manual(args.source, args.archive, args.out, verify_only=args.verify_only)
    print(json.dumps({k: v for k, v in res.items() if k != "images_by_folder"}, indent=2))


if __name__ == "__main__":
    main()
