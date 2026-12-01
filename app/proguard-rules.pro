# Reglas ProGuard de Gore I2V (minify deshabilitado hoy).
# Si se activa isMinifyEnabled, conservar las clases JNI:
-keep class com.gore.i2v.I2VEngine { *; }
-keepclasseswithmembernames class * {
    native <methods>;
}
