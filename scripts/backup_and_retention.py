"""Encrypted backup, isolated restore verification, and Group D deletion tool (G08 / BS-64-74)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from cryptography.fernet import Fernet

from app.config import get_settings
from app.storage import FirestoreStore, SQLiteStore, StoreConfig


def _make_store():
    cfg = get_settings()
    sc = StoreConfig(
        max_concurrent_sessions=cfg.max_concurrent_sessions,
        session_duration_seconds=cfg.session_duration_seconds,
        recovery_timeout_seconds=cfg.recovery_timeout_seconds,
        total_budget_thb=cfg.total_budget_thb,
        session_reserve_thb=cfg.session_reserve_thb,
        release_id=cfg.release_id,
        demo_window_start_iso=cfg.demo_window_start_iso,
        demo_window_end_iso=cfg.demo_window_end_iso,
        bypass_window_for_testing=cfg.bypass_window_for_testing,
    )
    if cfg.storage_backend == "firestore":
        return FirestoreStore(cfg.gcp_project_id, cfg.firestore_database, sc), cfg
    return SQLiteStore(cfg.sqlite_db_path, sc), cfg


def cmd_backup(out_dir: Path, key: str) -> None:
    store, _ = _make_store()
    out_dir.mkdir(parents=True, exist_ok=True)
    fernet = Fernet(key.encode("utf-8"))
    group_ac, group_d = store.export_groups()

    manifest = {}
    for label, payload in (("group_ac", group_ac), ("group_d", group_d)):
        raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        enc = fernet.encrypt(raw)
        target = out_dir / f"{label}.json.enc"
        target.write_bytes(enc)
        manifest[label] = {
            "file": str(target),
            "sha256_ciphertext": hashlib.sha256(enc).hexdigest(),
            "sha256_plaintext": hashlib.sha256(raw).hexdigest(),
        }
    manifest_path = out_dir / "backup_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def cmd_verify_restore(backup_dir: Path, key: str) -> None:
    fernet = Fernet(key.encode("utf-8"))
    manifest = json.loads((backup_dir / "backup_manifest.json").read_text(encoding="utf-8"))
    report = {}
    for label in ("group_ac", "group_d"):
        info = manifest[label]
        enc = Path(info["file"]).read_bytes()
        assert hashlib.sha256(enc).hexdigest() == info["sha256_ciphertext"], f"Ciphertext checksum mismatch for {label}"
        raw = fernet.decrypt(enc)
        assert hashlib.sha256(raw).hexdigest() == info["sha256_plaintext"], f"Plaintext checksum mismatch for {label}"
        parsed = json.loads(raw.decode("utf-8"))
        report[label] = {"verified": True, "keys": list(parsed.keys())}
    print(json.dumps(report, indent=2))


def cmd_delete_group_d() -> None:
    store, _ = _make_store()
    result = store.delete_group_d()
    # BS-73 / BS-88: post-deletion report contains aggregate counts ONLY, zero session IDs
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Virtual Farmer encrypted backup & Group D deletion")
    parser.add_argument("action", choices=["gen-key", "backup", "verify-restore", "delete-d"])
    parser.add_argument("--dir", default="./backups")
    parser.add_argument("--key", default="")
    args = parser.parse_args()

    if args.action == "gen-key":
        print(Fernet.generate_key().decode("utf-8"))
    elif args.action == "backup":
        assert args.key, "--key is required"
        cmd_backup(Path(args.dir), args.key)
    elif args.action == "verify-restore":
        assert args.key, "--key is required"
        cmd_verify_restore(Path(args.dir), args.key)
    elif args.action == "delete-d":
        cmd_delete_group_d()


if __name__ == "__main__":
    main()
