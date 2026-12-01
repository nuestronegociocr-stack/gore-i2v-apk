package com.gore.i2v

import android.content.Context
import android.content.SharedPreferences

/**
 * Configuración de telemetría (Supabase).
 *
 * Orden de resolución (el primero no vacío gana):
 *  1. SharedPreferences — la URL y la anon key se pegan desde la UI de la
 *     app (sin recompilar). Supabase → Settings → API → anon public.
 *  2. BuildConfig — inyectado desde gradle.properties
 *     (SUPABASE_URL / SUPABASE_ANON_KEY) en tiempo de compilación.
 *
 * La tabla public.telemetry ya tiene RLS con política de INSERT para anon,
 * así que la app puede subir con la anon key sin service_role.
 */
object TelemetryConfig {

    private const val PREFS = "gore_i2v_telemetry"
    const val KEY_ENABLED = "enabled"
    const val KEY_URL = "supabase_url"
    const val KEY_ANON = "supabase_anon_key"

    fun prefs(context: Context): SharedPreferences =
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)

    fun isEnabled(context: Context): Boolean =
        prefs(context).getBoolean(KEY_ENABLED, false)

    fun setEnabled(context: Context, enabled: Boolean) {
        prefs(context).edit().putBoolean(KEY_ENABLED, enabled).apply()
    }

    fun url(context: Context): String {
        val fromPrefs = prefs(context).getString(KEY_URL, "")?.trim().orEmpty()
        if (fromPrefs.isNotEmpty()) return fromPrefs.trimEnd('/')
        return BuildConfig.SUPABASE_URL.trim().trimEnd('/')
    }

    fun anonKey(context: Context): String {
        val fromPrefs = prefs(context).getString(KEY_ANON, "")?.trim().orEmpty()
        if (fromPrefs.isNotEmpty()) return fromPrefs
        return BuildConfig.SUPABASE_ANON_KEY.trim()
    }

    fun save(context: Context, url: String, anonKey: String) {
        prefs(context).edit()
            .putString(KEY_URL, url.trim())
            .putString(KEY_ANON, anonKey.trim())
            .apply()
    }

    /** Configurado = hay URL + anon key (sin esto no se puede subir nada). */
    fun isConfigured(context: Context): Boolean =
        url(context).isNotEmpty() && anonKey(context).isNotEmpty()
}
