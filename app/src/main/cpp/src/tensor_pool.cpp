// tensor_pool.cpp — Pool de tensores cero-copia (AHardwareBuffer).
//
// Los buffers se asignan una sola vez con AHardwareBuffer_allocate() usando
// formato R16_FLOAT (FP16 nativo en el datapath del MT6899) y se bloquean con
// AHardwareBuffer_lock() para obtener el puntero CPU. A partir de ahí, el
// intérprete TFLite y el pool comparten el mismo almacenamiento: cero copias
// entre pasos de difusión, cero malloc en el bucle de 16 frames.

#include "tensor_pool.h"

#include <android/hardware_buffer.h>
#include <android/log.h>

#include <algorithm>
#include <cstring>

#define LOG_TAG "GoreI2V"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace gore::i2v {
namespace {

// Alineación de 64 bytes: múltiplo del registro SVE2 (128 bits) y de la línea
// de caché del Cortex-A725. Evita penalizaciones de acceso desalineado en los
// kernels I8MM/ASIMDDP de la NPU y de XNNPACK.
constexpr size_t kAlignment = 64;

size_t AlignUp(size_t n, size_t alignment) {
  return (n + alignment - 1) & ~(alignment - 1);
}

}  // namespace

std::unique_ptr<TensorBuffer> TensorBuffer::Create(size_t bytes) {
  const size_t aligned = AlignUp(bytes, kAlignment);

  // AHardwareBuffer necesita dimensiones 2D. Representamos el tensor como una
  // fila de `aligned/2` elementos FP16 (R16_FLOAT = 2 bytes por elemento).
  const uint32_t width = static_cast<uint32_t>(aligned / sizeof(uint16_t));
  const uint32_t height = 1;

  AHardwareBuffer_Desc desc = {};
  desc.width = width;
  desc.height = height;
  desc.layers = 1;
#ifndef AHARDWAREBUFFER_FORMAT_R16_FLOAT  // solo en headers NDK de API 33+; valor estable
#define AHARDWAREBUFFER_FORMAT_R16_FLOAT 0x16
#endif
  desc.format = AHARDWAREBUFFER_FORMAT_R16_FLOAT;
  desc.usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
               AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN;
  desc.stride = 0;  // 0 = stride == width (sin padding)

  AHardwareBuffer* buffer = nullptr;
  if (AHardwareBuffer_allocate(&desc, &buffer) != 0 || buffer == nullptr) {
    LOGE("AHardwareBuffer_allocate falló (%zu B)", aligned);
    return nullptr;
  }

  void* ptr = nullptr;
  if (AHardwareBuffer_lock(buffer, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN |
                                       AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN,
                           -1, nullptr, &ptr) != 0 ||
      ptr == nullptr) {
    LOGE("AHardwareBuffer_lock falló");
    AHardwareBuffer_release(buffer);
    return nullptr;
  }

  auto tb = std::unique_ptr<TensorBuffer>(new TensorBuffer());
  tb->buffer_ = buffer;
  tb->data_ = static_cast<float*>(ptr);
  tb->bytes_ = aligned;
  return tb;
}

TensorBuffer::~TensorBuffer() {
  if (buffer_ != nullptr) {
    AHardwareBuffer_unlock(buffer_, nullptr);
    AHardwareBuffer_release(buffer_);
  }
}

void TensorBuffer::Fill(float value) {
  const size_t count = bytes_ / sizeof(float);
  std::fill(data_, data_ + count, value);
}

bool TensorPool::Init(size_t bytes, size_t count) {
  Release();
  buffers_.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    auto buf = TensorBuffer::Create(bytes);
    if (buf == nullptr) {
      Release();  // Sin estado parcial: o el pool completo o nada.
      return false;
    }
    buffers_.push_back(std::move(buf));
  }
  buffer_bytes_ = bytes;
  return true;
}

void TensorPool::Release() {
  buffers_.clear();
  buffer_bytes_ = 0;
}

}  // namespace gore::i2v
