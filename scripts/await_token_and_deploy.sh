#!/usr/bin/env bash
# await_token_and_deploy.sh — reintenta el push cada 60 s; al primer éxito aplica
# los metadatos SEO (homepage + 20 topics) y lanza el deploy completo.
set -u
TOKEN="${GITHUB_TOKEN:?definir GITHUB_TOKEN}"
REPO="nuestronegociocr-stack/gore-i2v-apk"
cd "$(dirname "$0")/.."
for i in $(seq 1 30); do
  echo "[vigia2] intento $i: git push main …"
  if git push "https://x-access-token:${TOKEN}@github.com/${REPO}.git" main:main >/tmp/push_try.log 2>&1; then
    echo "[vigia2] PUSH ✓ — aplicando metadatos SEO"
    curl -s -X PATCH -H "Authorization: Bearer $TOKEN" -H "Accept: application/vnd.github+json" \
      -d '{"homepage":"https://gore-i2v-telemetry-ai-c81d.vercel.app"}' \
      "https://api.github.com/repos/${REPO}" -o /dev/null -w "   homepage: HTTP %{http_code}\n"
    curl -s -X PUT -H "Authorization: Bearer $TOKEN" -H "Accept: application/vnd.github+json" \
      -d '{"names":["image-to-video","i2v","animatediff","animatediff-lightning","diffusion-models","stable-diffusion","mobile-diffusion","on-device-ai","edge-ai","video-generation","npu","mediatek","dimensity-8400","mt6899","neuropilot","litert","tensorflow-lite","nnapi","quantization","android"]}' \
      "https://api.github.com/repos/${REPO}/topics" -o /dev/null -w "   topics: HTTP %{http_code}\n"
    echo "[vigia2] lanzando deploy completo (dispatch + monitoreo + descarga)"
    exec python3 scripts/deploy_github.py --poll-min 45
  fi
  tail -1 /tmp/push_try.log
  sleep 60
done
echo "[vigia2] timeout 30 min: el token sigue sin permiso de escritura"
exit 1
