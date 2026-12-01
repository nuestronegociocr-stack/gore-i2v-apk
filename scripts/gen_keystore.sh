#!/usr/bin/env bash
# gen_keystore.sh — Genera el keystore de release + keystore.properties.
# Uso:  ./scripts/gen_keystore.sh
#   STORE_PASS=xxx KEY_PASS=yyy ./scripts/gen_keystore.sh   # contraseñas propias
# IMPORTANTE: el .keystore NUNCA se commitea (ver .gitignore).
set -euo pipefail
cd "$(dirname "$0")/.."

STORE="gore-i2v-release.keystore"
ALIAS="gore-i2v"
STORE_PASS="${STORE_PASS:-gorei2v}"
KEY_PASS="${KEY_PASS:-gorei2v}"

if [ -f "$STORE" ]; then
    echo "[keystore] Ya existe $STORE — no se sobrescribe."
    exit 0
fi

keytool -genkeypair -v \
    -keystore "$STORE" -alias "$ALIAS" \
    -keyalg RSA -keysize 4096 -validity 10000 \
    -storepass "$STORE_PASS" -keypass "$KEY_PASS" \
    -dname "CN=Gore I2V, OU=Mobile, O=Gore AI Studio, L=San Jose, ST=San Jose, C=CR"

cat > keystore.properties <<EOF
storeFile=../$STORE
storePassword=$STORE_PASS
keyAlias=$ALIAS
keyPassword=$KEY_PASS
EOF

echo "[keystore] Listo: $STORE + keystore.properties"
echo "[keystore] Cambia las contraseñas por defecto antes del release público."
echo "[keystore] Compila firmado con: gradle :app:assembleRelease"
