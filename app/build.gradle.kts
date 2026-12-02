// app/build.gradle.kts — Gore I2V (APK nativo, arm64-v8a)
import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.gore.i2v"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.gore.i2v"
        minSdk = 29          // Android 10+ (AHardwareBuffer, NNAPI maduro)
        targetSdk = 35
        versionCode = 2
        versionName = "0.2.0"

        // Solo arm64-v8a: Cortex-A725 (ARMv9.2-A) del MT6899.
        ndk {
            abiFilters += "arm64-v8a"
        }

        // Telemetría Supabase (opcional): se inyecta desde gradle.properties
        // (SUPABASE_URL / SUPABASE_ANON_KEY) o se pega desde la UI de la app.
        val supabaseUrl = (project.findProperty("SUPABASE_URL") as? String) ?: ""
        val supabaseAnon = (project.findProperty("SUPABASE_ANON_KEY") as? String) ?: ""
        buildConfigField("String", "SUPABASE_URL", "\"$supabaseUrl\"")
        buildConfigField("String", "SUPABASE_ANON_KEY", "\"$supabaseAnon\"")

        externalNativeBuild {
            cmake {
                cppFlags += "-std=c++17"
                arguments += "-DANDROID_STL=c++_static"
            }
        }
    }

    buildFeatures {
        buildConfig = true
    }

    // Firma de release (opcional): scripts/gen_keystore.sh crea
    // keystore.properties + gore-i2v-release.keystore. Sin ellos, el release
    // se construye sin firmar (suficiente para artifacts de CI).
    val keystorePropsFile = rootProject.file("keystore.properties")
    val keystoreProps = if (keystorePropsFile.exists()) {
        Properties().apply { keystorePropsFile.inputStream().use { load(it) } }
    } else null

    signingConfigs {
        // Keystore de sideload COMMITEADO a propósito (app/sideload.keystore):
        // TODAS las compilaciones deben firmar con la MISMA llave, o Android
        // rechaza las actualizaciones con «conflicto con un paquete» (cada
        // runner de CI genera una llave efímera distinta si no se fija una).
        create("sideload") {
            storeFile = file("sideload.keystore")
            storePassword = "gorei2v"
            keyAlias = "gore-i2v"
            keyPassword = "gorei2v"
        }
        if (keystoreProps != null) {
            create("release") {
                storeFile = file(keystoreProps.getProperty("storeFile"))
                storePassword = keystoreProps.getProperty("storePassword")
                keyAlias = keystoreProps.getProperty("keyAlias")
                keyPassword = keystoreProps.getProperty("keyPassword")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            signingConfig = signingConfigs.findByName("release")
                ?: signingConfigs.getByName("sideload")
        }
        debug {
            isDebuggable = true
            signingConfig = signingConfigs.getByName("sideload")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    packaging {
        jniLibs {
            // libtensorflowlite_jni.so llega vía src/main/jniLibs (script de descarga).
            useLegacyPackaging = true
        }
    }
}

dependencies {
    // AndroidX + Material (UI)
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.activity:activity-ktx:1.9.3")

    // Corrutinas (pipeline fuera del hilo UI)
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")

    // NOTA: TensorFlow Lite NO se declara aquí como dependencia Maven.
    // El script scripts/download_tflite.sh descarga el AAR oficial 2.17.0 de
    // Maven Central y coloca:
    //   - headers C API  → app/src/main/cpp/third_party/tflite/headers
    //   - libtensorflowlite_jni.so (arm64-v8a) → app/src/main/jniLibs/arm64-v8a
    // Gradle empaqueta el .so en el APK automáticamente desde jniLibs.
    // El motor usa solo el C API vía JNI (sin la API Java de TFLite).
}
