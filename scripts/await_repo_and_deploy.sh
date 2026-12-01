#!/usr/bin/env bash
# await_repo_and_deploy.sh — vigía: espera a que el repo exista y ejecuta el deploy completo.
set -u
TOKEN="${GITHUB_TOKEN:?definir GITHUB_TOKEN}"
LOGIN="nuestronegociocr-stack"
REPO="gore-i2v-apk"
for i in $(seq 1 80); do
  code=$(curl -s -o /dev/null -w "%{http_code}" \
    -H "Authorization: Bearer $TOKEN" -H "X-GitHub-Api-Version: 2022-11-28" \
    "https://api.github.com/repos/$LOGIN/$REPO")
  echo "[vigia] intento $i: repos/$LOGIN/$REPO → HTTP $code"
  if [ "$code" = "200" ]; then
    echo "[vigia] repo existe ✓ — lanzando deploy_github.py"
    exec python3 scripts/deploy_github.py --poll-min 45
  fi
  sleep 15
done
echo "[vigia] timeout (20 min): el repo no apareció"
exit 1
