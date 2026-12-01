#!/usr/bin/env bash
# watch_and_fetch.sh — espera las conclusiones de convert-models y build-apk
# y descarga Release + artifacts a dist/.
set -u
T="${GITHUB_TOKEN:?}"
A="Authorization: token $T"
R="https://api.github.com/repos/nuestronegociocr-stack/gore-i2v-apk"
cd "$(dirname "$0")/.."
mkdir -p dist
for i in $(seq 1 55); do
  status=$(curl -s -H "$A" "$R/actions/runs?per_page=8" | python3 -c "
import json,sys
runs=json.load(sys.stdin)['workflow_runs']
latest={}
for r in runs:
    n=r['name']
    if r.get('conclusion')=='skipped': continue   # encadenados vacíos no cuentan
    if n not in latest or r['id']>latest[n]['id']: latest[n]=r
for r in runs:
    n=r['name']
    if n not in latest: latest[n]=r
for n,r in sorted(latest.items()):
    print(f\"{n}#{r['run_number']}:{r['status']}/{r.get('conclusion')}\", end='  ')
print()
conv=latest.get('convert-models'); build=latest.get('build-apk')
if conv and build and conv.get('conclusion') and build.get('conclusion'):
    print('ALL_DONE', conv['conclusion'], build['conclusion'])
")
  echo "[watch] $i: $status"
  if echo "$status" | grep -q ALL_DONE; then
    echo "[watch] conclusiones alcanzadas — descargando entregables"
    # Release models-latest (assets)
    rel=$(curl -s -H "$A" "$R/releases/tags/models-latest")
    echo "$rel" | python3 -c "
import json,sys
d=json.load(sys.stdin)
for a in d.get('assets',[]): print(a['id'], a['name'])" | while read -r id name; do
      curl -sL -H "$A" -H "Accept: application/octet-stream" \
        "$R/releases/assets/$id" -o "dist/$name" && echo "  ↓ release/$name"
    done
    # Artifacts (zip)
    art=$(curl -s -H "$A" "$R/actions/artifacts?name=gore-i2v-apks&per_page=1")
    aid=$(echo "$art" | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['artifacts'][0]['id'] if d.get('artifacts') else '')")
    if [ -n "$aid" ]; then
      curl -sL -H "$A" -H "Accept: application/octet-stream" \
        "$R/actions/artifacts/$aid/zip" -o dist/gore-i2v-apks.zip && echo "  ↓ gore-i2v-apks.zip"
    fi
    ls -lh dist/ 2>/dev/null
    echo "[watch] DONE"
    exit 0
  fi
  sleep 60
done
echo "[watch] timeout"
exit 1
