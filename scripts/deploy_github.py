#!/usr/bin/env python3
"""
deploy_github.py — Cadena completa de despliegue cloud con un PAT de GitHub.
Ejecuta TODO lo que depende de credenciales, en orden:

  1) Crea el repo gore-i2v-apk (público) si no existe          [POST /user/repos]
  2) git push de main (36 archivos commiteados)                 [push efímero con token]
  3) Secrets de Actions sellados con libsodium (sealed box)     [PUT …/actions/secrets/…]
  4) Dispara convert-models.yml (w8a16, all)                    [POST …/workflows/…/dispatches]
  5) Monitorea convert-models → build-apk hasta conclusion      [GET …/actions/runs]
  6) Descarga Release models-latest + artifacts a ./dist/       [GET …/releases|artifacts]

Uso:
  GITHUB_TOKEN=<PAT> python3 scripts/deploy_github.py [--repo-name gore-i2v-apk] [--poll-min 40]
  python3 scripts/deploy_github.py --dry-run      # valida entorno sin tocar nada

Seguridad:
  - El token NUNCA se escribe en disco; viaja solo en cabeceras Authorization
    y en la URL efímera del push (NO persistida en .git/config).
  - PAT recomendado: fine-grained, expiración 7 días, permisos mínimos:
    Contents: RW · Actions: RW · Secrets: RW · Administration: RW (solo para
    crear el repo; si el repo ya existe, basta Contents/Actions/Secrets).
  - Revocar el token al terminar (Settings → Developer settings → Tokens).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

API = "https://api.github.com"
SECRET_NAMES = ["KEYSTORE_B64", "KEYSTORE_PASSWORD", "KEY_ALIAS", "KEY_PASSWORD"]


def log(msg: str) -> None:
    print(f"[deploy] {msg}", flush=True)


def req(method: str, url: str, token: str | None = None, data=None, raw=False,
        accept: str = "application/vnd.github+json"):
    hdrs = {"Accept": accept, "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "gore-i2v-deploy"}
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    body = None
    if data is not None and not raw:
        body = json.dumps(data).encode()
        hdrs["Content-Type"] = "application/json"
    r = urllib.request.Request(url, data=body, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(r, timeout=90) as resp:
            payload = resp.read()
            if accept == "application/octet-stream" or raw:
                return resp.status, payload
            return resp.status, (json.loads(payload) if payload else None)
    except urllib.error.HTTPError as e:
        payload = e.read()
        try:
            return e.code, json.loads(payload)
        except Exception:
            return e.code, payload


def git(*args: str) -> None:
    subprocess.run(["git", *args], check=True, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def dry_run() -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log("DRY-RUN — plan que se ejecutará con GITHUB_TOKEN:")
    for i, s in enumerate([
        "POST /user/repos  {name: gore-i2v-apk, private: false}  (si no existe)",
        "git push <url-efímera-con-token> main  (sin persistir credenciales)",
        "GET /repos/…/actions/secrets/public-key → PUT 4 secrets (sealed box)",
        "POST /repos/…/actions/workflows/convert-models.yml/dispatches  {w8a16, all}",
        "GET /repos/…/actions/runs  (poll hasta conclusion de convert + build-apk)",
        "GET /repos/…/releases/tags/models-latest + artifacts → ./dist/",
    ], 1):
        log(f"  {i}. {s}")
    out = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=root)
    log(f"git limpio: {'✓' if not out.stdout.strip() else '✗ hay cambios sin commitear'}")
    try:
        import nacl.public  # noqa: F401
        log("PyNaCl (sealed box para secrets): ✓")
    except ImportError:
        log("PyNaCl NO instalado → pip install pynacl  (paso 3 lo requiere)")
    ks = os.path.join(root, "gore-i2v-release.keystore")
    log(f"keystore local: {'✓ (se sellarán los 4 secrets)' if os.path.exists(ks) else '✗ (release sin firmar hasta generar gen_keystore.sh)'}")
    log("dry-run OK — entorno listo.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Deploy cloud completo con PAT de GitHub")
    ap.add_argument("--repo-name", default="gore-i2v-apk")
    ap.add_argument("--poll-min", type=int, default=40, help="máx. minutos de monitoreo")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        return dry_run()

    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        log("ERROR: define GITHUB_TOKEN en el entorno (o usa --dry-run).")
        return 2

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 0) Identidad
    st, me = req("GET", f"{API}/user", token)
    if st != 200:
        log(f"token rechazado por la API ({st}): {me}")
        return 3
    login = me["login"]
    log(f"autenticado como {login}")

    # 1) Crear repo (si no existe)
    st, repo = req("GET", f"{API}/repos/{login}/{args.repo_name}", token)
    if st == 404:
        log(f"creando repo público {login}/{args.repo_name} …")
        st, repo = req("POST", f"{API}/user/repos", token,
                       {"name": args.repo_name, "private": False,
                        "description": "Gore I2V — Image-to-Video nativo para Xiaomi 15T (MT6899)"})
        if st not in (200, 201):
            log(f"no se pudo crear el repo ({st}): {repo}")
            return 4
        log("repo creado ✓")
    else:
        log(f"repo ya existe: {login}/{args.repo_name} ✓")

    # 2) Push (URL efímera con token; NUNCA se guarda en .git/config)
    log("haciendo git push de main …")
    push_url = f"https://x-access-token:{token}@github.com/{login}/{args.repo_name}.git"
    try:
        subprocess.run(["git", "remote", "remove", "origin"], cwd=root,
                       capture_output=True)  # limpiar remoto sucio si lo hubiera
    except Exception:
        pass
    git("remote", "add", "origin", f"https://github.com/{login}/{args.repo_name}.git")
    r = subprocess.run(["git", "push", push_url, "main:main"], cwd=root,
                       capture_output=True, text=True)
    if r.returncode != 0:
        log(f"push falló: {r.stderr[-500:]}")
        return 5
    log("push main ✓ (36 archivos)")

    # 3) Secrets de Actions (sealed box con la public key del repo)
    ks_path = os.path.join(root, "gore-i2v-release.keystore")
    props_path = os.path.join(root, "keystore.properties")
    values = {}
    if os.path.exists(ks_path) and os.path.exists(props_path):
        props = dict(l.strip().split("=", 1) for l in open(props_path) if "=" in l)
        values = {
            "KEYSTORE_B64": base64.b64encode(open(ks_path, "rb").read()).decode(),
            "KEYSTORE_PASSWORD": props.get("storePassword", ""),
            "KEY_ALIAS": props.get("keyAlias", ""),
            "KEY_PASSWORD": props.get("keyPassword", ""),
        }
    else:
        log("AVISO: sin keystore local → los 4 secrets se omiten; release sin firmar (solo pruebas).")

    if values:
        import nacl.public
        st, pk = req("GET", f"{API}/repos/{login}/{args.repo_name}/actions/secrets/public-key", token)
        if st != 200:
            log(f"public key de secrets no disponible ({st})")
            return 6
        pub = nacl.public.PublicKey(pk["key"], nacl.encoding.Base64Encoder())
        box = nacl.public.SealedBox(pub)
        for name in SECRET_NAMES:
            sealed = base64.b64encode(box.encrypt(values[name].encode())).decode()
            st, _ = req("PUT", f"{API}/repos/{login}/{args.repo_name}/actions/secrets/{name}",
                        token, {"encrypted_value": sealed, "key_id": pk["key_id"]})
            log(f"secret {name}: {'✓' if st in (201, 204) else f'✗ ({st})'}")

    # 4) Disparar convert-models (retry: GitHub tarda unos segundos en indexar
    #    los workflows recién pusheados → 404 transitorio)
    for attempt in range(1, 7):
        st, _ = req("POST", f"{API}/repos/{login}/{args.repo_name}/actions/workflows/convert-models.yml/dispatches",
                    token, {"ref": "main", "inputs": {"quant_mode": "w8a16", "stage": "all"}})
        if st in (200, 201, 204):
            break
        log(f"dispatch intento {attempt} → {st} (indexación de workflow); reintentando en 15 s …")
        time.sleep(15)
    if st not in (200, 201, 204):
        log(f"dispatch falló ({st})")
        return 7
    log("convert-models disparado ✓ (convierte ~15–25 min y encadena build-apk)")

    # 5) Monitoreo hasta conclusion
    deadline = time.time() + args.poll_min * 60
    seen: dict[str, dict] = {}
    while time.time() < deadline:
        st, data = req("GET", f"{API}/repos/{login}/{args.repo_name}/actions/runs?per_page=10", token)
        if st == 200:
            for run in data.get("workflow_runs", []):
                seen.setdefault(run["name"], run)
                if run["id"] >= seen[run["name"]]["id"]:
                    seen[run["name"]] = run
            states = {n: (r.get("status"), r.get("conclusion")) for n, r in seen.items()}
            log(f"estado: {states}")
            names = set(seen)
            if {"convert-models", "build-apk"} <= names and all(
                r.get("conclusion") for r in seen.values()
            ):
                break
        time.sleep(30)
    results = {n: r.get("conclusion") for n, r in seen.items()}
    log(f"conclusiones finales: {results}")
    if any(c not in ("success", None) for c in results.values()) or "build-apk" not in seen:
        log("Hay runs fallidos o incompletos — revisar Actions; el log se adjunta al reporte.")
        # no abortar: igual descargar lo que haya

    # 6) Descargar Release + artifacts a ./dist/
    dist = os.path.join(root, "dist")
    os.makedirs(dist, exist_ok=True)
    st, rel = req("GET", f"{API}/repos/{login}/{args.repo_name}/releases/tags/models-latest", token)
    if st == 200:
        for a in rel.get("assets", []):
            st2, blob = req("GET", f"{API}/repos/{login}/{args.repo_name}/releases/assets/{a['id']}",
                            token, accept="application/octet-stream")
            if st2 == 200:
                open(os.path.join(dist, a["name"]), "wb").write(blob)
                log(f"release asset ↓ {a['name']} ({len(blob)} B)")
    else:
        log(f"release models-latest aún no existe ({st})")
    st, data = req("GET", f"{API}/repos/{login}/{args.repo_name}/actions/artifacts?name=gore-i2v-apks", token)
    if st == 200 and data.get("artifacts"):
        art = data["artifacts"][0]
        st2, blob = req("GET", art["archive_download_url"], token, accept="application/octet-stream")
        if st2 == 200:
            open(os.path.join(dist, "gore-i2v-apks.zip"), "wb").write(blob)
            log(f"artifact ↓ gore-i2v-apks.zip ({len(blob)} B)")

    log(f"DONE — entregables en {dist}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
