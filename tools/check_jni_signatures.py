#!/usr/bin/env python3
"""check_jni_signatures.py — Verifica el contrato JNI Kotlin ↔ C++.

Compara los `external fun` de I2VEngine.kt con las tablas JNINativeMethod de
jni_bridge.cpp y falla si:
  · falta un método registrado,
  · la firma (descriptor JNI) no coincide,
  · el método está registrado en la clase equivocada (Companion vs instancia).

Historia: un registro en la clase equivocada hizo que ART abortara el proceso
con `NoSuchMethodError: ... I2VEngine$Companion;.nativeInvoke` al generar.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KT = ROOT / "app/src/main/java/com/gore/i2v/I2VEngine.kt"
CPP = ROOT / "app/src/main/cpp/src/jni_bridge.cpp"

PRIM = {"Int": "I", "Long": "J", "Float": "F", "Double": "D", "Boolean": "Z",
        "Byte": "B", "Short": "S", "Char": "C", "Unit": "V", "String": "Ljava/lang/String;"}


def descriptor(params: str, ret: str) -> str:
    def jtype(t: str) -> str:
        t = t.strip()
        arr = 0
        while t.endswith("Array") and t not in ("String",):
            t = t[: -len("Array")]
            arr += 1
        base = PRIM.get(t, f"L{t.replace('.', '/')};")
        return "[" * arr + base

    def one(p: str) -> str:
        p = p.strip()
        return jtype(p.split(":")[1].split("=")[0])

    args = "".join(one(p) for p in params.split(",") if p.strip())
    return f"({args}){jtype(ret)}"


def kotlin_externals() -> dict:
    src = KT.read_text()
    # Separa cuerpo de clase vs companion object (nivel de indentación).
    comp_start = re.search(r"^\s*companion object \{", src, re.M)
    if not comp_start:
        sys.exit("No se encontró companion object en I2VEngine.kt")
    head, comp = src[: comp_start.start()], src[comp_start.start():]
    out = {}
    pat = re.compile(
        r"external fun (\w+)\(([^)]*)\)(?:\s*:\s*([\w<>?]+))?", re.M)
    for m in pat.finditer(head):
        out[m.group(1)] = ("com/gore/i2v/I2VEngine",
                           descriptor(m.group(2), m.group(3) or "Unit"))
    for m in pat.finditer(comp):
        out[m.group(1)] = ("com/gore/i2v/I2VEngine$Companion",
                           descriptor(m.group(2), m.group(3) or "Unit"))
    return out


def cpp_registrations() -> dict:
    src = CPP.read_text()
    out = {}
    for cls, table in re.findall(
            r'"(com/gore/i2v/[\w$]+)",\s*(k\w+Methods)', src):
        block = re.search(
            rf"{table}\[\] = \{{(.*?)\}};", src, re.S)
        if not block:
            sys.exit(f"No se encontró la tabla {table}")
        for name, sig in re.findall(
                r'\{"(\w+)",\s*"([^"]+)"', block.group(1)):
            out[name] = (cls, sig)
    return out


def main() -> int:
    kt, cpp = kotlin_externals(), cpp_registrations()
    ok = True
    for name, (cls, sig) in sorted(kt.items()):
        got = cpp.get(name)
        if got is None:
            print(f"✗ {name}: NO registrado en jni_bridge.cpp")
            ok = False
        elif got != (cls, sig):
            print(f"✗ {name}: Kotlin dice {cls} {sig}")
            print(f"           C++ registra {got[0]} {got[1]}")
            ok = False
        else:
            print(f"✓ {name} → {cls} {sig}")
    for name in sorted(set(cpp) - set(kt)):
        print(f"✗ {name}: registrado en C++ pero no existe en Kotlin")
        ok = False
    print("\nJNI: OK" if ok else "\nJNI: FIRMAS INCONSISTENTES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
