"""
One-command SFTP deployer for Hostinger (uploads ONLY docs/ — never exposes Python code).
Reads credentials from .env (ignored by git). Hostinger default SFTP port is 65002.
"""

from __future__ import annotations

import os
import posixpath
from pathlib import Path

import paramiko
from dotenv import load_dotenv

from config import BASE_DIR, DOCS_DIR


def _ensure_remote_dir(sftp: paramiko.SFTPClient, remote_dir: str) -> None:
    parts = [p for p in remote_dir.strip("/").split("/") if p]
    current = "/" if remote_dir.startswith("/") else ""
    for part in parts:
        current = posixpath.join(current, part)
        try:
            sftp.stat(current)
        except FileNotFoundError:
            sftp.mkdir(current)


def deploy_docs_to_hostinger() -> None:
    load_dotenv(BASE_DIR / ".env")

    host = os.getenv("HOSTINGER_HOST", "").strip()
    port = int(os.getenv("HOSTINGER_PORT", "65002"))
    user = os.getenv("HOSTINGER_USER", "").strip()
    password = os.getenv("HOSTINGER_PASSWORD", "").strip()
    key_path = os.getenv("HOSTINGER_SSH_KEY", "").strip()
    remote_root = os.getenv("HOSTINGER_REMOTE_DIR", "public_html/amazonia").strip()

    if not host or not user or (not password and not key_path):
        raise SystemExit(
            "Faltan credenciales en .env. Copia .env.example a .env y completa "
            "HOSTINGER_HOST, HOSTINGER_USER y HOSTINGER_PASSWORD (o HOSTINGER_SSH_KEY)."
        )

    files = [p for p in sorted(DOCS_DIR.rglob("*")) if p.is_file()]
    if not files:
        raise SystemExit("La carpeta docs/ está vacía. Corre primero `python -m src.dossier_builder`.")

    print(f"Conectando vía SFTP a {user}@{host}:{port} -> {remote_root}")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    connect_kwargs = {"hostname": host, "port": port, "username": user, "timeout": 20}
    if key_path:
        connect_kwargs["key_filename"] = key_path
    else:
        connect_kwargs["password"] = password

    ssh.connect(**connect_kwargs)
    try:
        sftp = ssh.open_sftp()
        _ensure_remote_dir(sftp, remote_root)
        uploaded = 0
        for local_file in files:
            rel = local_file.relative_to(DOCS_DIR).as_posix()
            remote_path = posixpath.join(remote_root, rel)
            _ensure_remote_dir(sftp, posixpath.dirname(remote_path))
            sftp.put(str(local_file), remote_path)
            uploaded += 1
            print(f"  ↑ {rel}")
        sftp.close()
        print(f"Deploy completado en Hostinger: {uploaded} archivos subidos a {remote_root}")
    finally:
        ssh.close()


if __name__ == "__main__":
    deploy_docs_to_hostinger()
