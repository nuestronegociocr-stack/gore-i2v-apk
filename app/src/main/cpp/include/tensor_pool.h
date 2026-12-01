// tensor_pool.h — Pool de tensores cero-copia basado en AHardwareBuffer.
//
// El bus CPU↔NPU del MT6899 mide 0,59 GB/s frente a 33,11 GB/s de la DRAM:
// copiar tensores entre pasos costaría 56× más que computar. Este pool asigna
// los buffers de E/S UNA vez (alineados a 64 B para SVE2/I8MM) y los reutiliza
// durante toda la generación (16 frames), eliminando malloc/free del bucle
// caliente y las copias intermedias.
#pragma once

#include <android/hardware_buffer.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace gore::i2v {

// Buffer de tensor persistente respaldado por AHardwareBuffer.
//
// Formato: R16_FLOAT (FP16) cuando el datapath lo soporta (Mali-G720 y NPU
// 880 aceptan FP16 nativo); en caso contrario R32_FLOAT. La alineación de
// 64 bytes garantiza accesos vectoriales SVE2 de 128 bits sin penalización.
class TensorBuffer {
 public:
  // Asigna un buffer de `bytes` bytes. Devuelve nullptr si falla.
  static std::unique_ptr<TensorBuffer> Create(size_t bytes);

  ~TensorBuffer();

  TensorBuffer(const TensorBuffer&) = delete;
  TensorBuffer& operator=(const TensorBuffer&) = delete;

  // Puntero crudo al almacenamiento (válido mientras el buffer exista).
  // Se obtiene vía AHardwareBuffer_lock (CPU_ACCESS_RW) una sola vez.
  float* Data() { return data_; }
  const float* Data() const { return data_; }

  size_t Bytes() const { return bytes_; }

  // Rellena el buffer con un valor (p. ej. ruido gaussiano inicial).
  void Fill(float value);

 private:
  TensorBuffer() = default;

  AHardwareBuffer* buffer_ = nullptr;
  float* data_ = nullptr;
  size_t bytes_ = 0;
};

// Pool con un conjunto fijo de buffers de E/S para un subgrafo dado.
// Los buffers se crean al construir el pool y se reutilizan en cada frame:
// cero asignaciones durante la generación.
class TensorPool {
 public:
  // Crea `count` buffers de `bytes` bytes cada uno.
  // Devuelve false si alguna asignación falla (sin estado parcial).
  bool Init(size_t bytes, size_t count);

  // Buffer del índice i (rotación circular entre frames).
  TensorBuffer* At(size_t i) { return buffers_[i % buffers_.size()].get(); }

  size_t Count() const { return buffers_.size(); }
  size_t BufferBytes() const { return buffer_bytes_; }

  // Libera todos los buffers (al descargar el subgrafo).
  void Release();

 private:
  std::vector<std::unique_ptr<TensorBuffer>> buffers_;
  size_t buffer_bytes_ = 0;
};

}  // namespace gore::i2v
