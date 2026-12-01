package com.gore.i2v

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import org.json.JSONObject

/**
 * Snapshot del dispositivo en el instante de la medición.
 *
 * Todo lo que el análisis científico necesita para correlacionar
 * rendimiento ↔ estado físico del silicio (ver docs/ANALISIS_CIENTIFICO.md):
 * RAM disponible, estado térmico del SoC, batería, red y versión de la app.
 */
object DeviceInfo {

    fun collect(context: Context): JSONObject {
        val o = JSONObject()
        o.put("manufacturer", Build.MANUFACTURER)
        o.put("model", Build.MODEL)
        o.put("device", Build.DEVICE)
        o.put("android_version", Build.VERSION.RELEASE ?: "unknown")
        o.put("sdk_int", Build.VERSION.SDK_INT)
        o.put("soc_manufacturer", socManufacturer())
        o.put("soc_model", socModel())
        o.put("cpu_cores", Runtime.getRuntime().availableProcessors())
        o.put("app_version", BuildConfig.VERSION_NAME)
        o.put("timestamp_utc", java.time.Instant.now().toString())
        o.put("ram_total_mb", ramTotalMb(context))
        o.put("ram_avail_mb", ramAvailMb(context))
        o.put("thermal_status", thermalStatus(context))
        o.put("battery_pct", batteryPct(context))
        o.put("battery_charging", batteryCharging(context))
        o.put("network", networkType(context))
        return o
    }

    private fun socManufacturer(): String =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MANUFACTURER ?: "MediaTek"
        } else "MediaTek"

    private fun socModel(): String =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MODEL ?: "MT6899"
        } else "MT6899"

    private fun ramTotalMb(context: Context): Long {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mi = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mi)
        return mi.totalMem / (1024 * 1024)
    }

    private fun ramAvailMb(context: Context): Long {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mi = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mi)
        return mi.availMem / (1024 * 1024)
    }

    /** PowerManager.getCurrentThermalStatus(): 0=none … 6=shutdown (API 29+). */
    private fun thermalStatus(context: Context): Int = try {
        val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager
        pm.currentThermalStatus
    } catch (_: Exception) {
        -1
    }

    private fun batteryPct(context: Context): Int {
        val intent = context.registerReceiver(
            null, IntentFilter(Intent.ACTION_BATTERY_CHANGED)
        ) ?: return -1
        val level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
        val scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, 100)
        return if (level >= 0 && scale > 0) (level * 100 / scale) else -1
    }

    private fun batteryCharging(context: Context): Boolean {
        val intent = context.registerReceiver(
            null, IntentFilter(Intent.ACTION_BATTERY_CHANGED)
        ) ?: return false
        val status = intent.getIntExtra(BatteryManager.EXTRA_STATUS, -1)
        return status == BatteryManager.BATTERY_STATUS_CHARGING ||
            status == BatteryManager.BATTERY_STATUS_FULL
    }

    private fun networkType(context: Context): String {
        val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val caps = cm.getNetworkCapabilities(cm.activeNetwork) ?: return "none"
        return when {
            caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED) &&
                caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) -> "wifi"
            caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED) &&
                caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) -> "cellular"
            caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) -> "other"
            else -> "none"
        }
    }
}
