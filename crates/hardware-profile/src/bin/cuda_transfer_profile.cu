#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr std::size_t kMiB = 1024 * 1024;
constexpr int kRepeats = 5;
constexpr std::size_t kTotalBytesPerTrial = 64 * kMiB;

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(error));
        std::exit(EXIT_FAILURE);
    }
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    if (values.size() % 2 != 0) return values[middle];
    return (values[middle - 1] + values[middle]) / 2.0;
}

std::size_t copies_for(std::size_t bytes) {
    return std::max<std::size_t>(2, kTotalBytesPerTrial / bytes);
}

template <typename Copy>
void benchmark_transfer(
    const char* mode,
    std::size_t bytes,
    std::size_t copies,
    cudaStream_t stream,
    Copy copy
) {
    std::vector<double> rates;
    rates.reserve(kRepeats);
    for (int repeat = 0; repeat < kRepeats; ++repeat) {
        check(cudaStreamSynchronize(stream), "synchronize before transfer trial");
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < copies; ++i) copy();
        check(cudaStreamSynchronize(stream), "synchronize transfer trial");
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        rates.push_back((static_cast<double>(bytes) * copies / kMiB) / seconds);
    }
    const double rate = median(rates);
    const double milliseconds = static_cast<double>(bytes) * copies / kMiB / rate * 1000.0 / copies;
    std::printf("%s\t%zu\t%zu\t%.3f\t%.2f\n", mode, bytes, copies, milliseconds, rate);
}

void benchmark_ram_copy(std::size_t bytes, std::vector<std::uint8_t>& source,
                        std::vector<std::uint8_t>& destination, std::uint64_t& checksum) {
    const std::size_t copies = std::max<std::size_t>(4, 256 * kMiB / bytes);
    std::vector<double> rates;
    rates.reserve(kRepeats);
    for (int repeat = 0; repeat < kRepeats; ++repeat) {
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < copies; ++i) {
            std::memcpy(destination.data(), source.data(), bytes);
            checksum += destination[(i * 4099) % bytes];
        }
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        rates.push_back((static_cast<double>(bytes) * copies / kMiB) / seconds);
    }
    const double rate = median(rates);
    const double milliseconds = static_cast<double>(bytes) / kMiB / rate * 1000.0;
    std::printf("ram_memcpy\t%zu\t%zu\t%.3f\t%.2f\n", bytes, copies, milliseconds, rate);
}

}  // namespace

int main() {
    int device = 0;
    check(cudaSetDevice(device), "select CUDA device");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device), "read CUDA device properties");

    constexpr std::size_t kMaxBytes = 32 * kMiB;
    std::vector<std::uint8_t> pageable_source(kMaxBytes, 0);
    std::vector<std::uint8_t> pageable_destination(kMaxBytes, 0);
    std::uint64_t checksum = 0;
    for (std::size_t i = 0; i < kMaxBytes; ++i) {
        pageable_source[i] = static_cast<std::uint8_t>((i * 131U + 17U) & 0xffU);
    }

    std::uint8_t* pinned_source = nullptr;
    std::uint8_t* pinned_destination = nullptr;
    std::uint8_t* device_buffer = nullptr;
    check(cudaHostAlloc(reinterpret_cast<void**>(&pinned_source), kMaxBytes, cudaHostAllocPortable),
          "allocate pinned source");
    check(cudaHostAlloc(reinterpret_cast<void**>(&pinned_destination), kMaxBytes, cudaHostAllocPortable),
          "allocate pinned destination");
    check(cudaMalloc(reinterpret_cast<void**>(&device_buffer), kMaxBytes), "allocate device buffer");
    std::memcpy(pinned_source, pageable_source.data(), kMaxBytes);
    std::memset(pinned_destination, 0, kMaxBytes);

    cudaStream_t stream{};
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create CUDA stream");
    std::printf("# device\t%s\n", properties.name);
    std::printf("# total_global_memory_bytes\t%zu\n", properties.totalGlobalMem);
    std::printf("mode\tbytes\tcopies_per_trial\tmedian_ms_per_copy\tmedian_MiB_per_second\n");

    constexpr std::size_t sizes[] = {64 * 1024, 1 * kMiB, 8 * kMiB, 32 * kMiB};
    for (const std::size_t bytes : sizes) {
        const std::size_t copies = copies_for(bytes);
        benchmark_ram_copy(bytes, pageable_source, pageable_destination, checksum);
        benchmark_transfer("h2d_pageable", bytes, copies, stream, [&] {
            check(cudaMemcpyAsync(device_buffer, pageable_source.data(), bytes,
                                  cudaMemcpyHostToDevice, stream), "pageable H2D copy");
        });
        benchmark_transfer("h2d_pinned", bytes, copies, stream, [&] {
            check(cudaMemcpyAsync(device_buffer, pinned_source, bytes,
                                  cudaMemcpyHostToDevice, stream), "pinned H2D copy");
        });
        benchmark_transfer("d2h_pageable", bytes, copies, stream, [&] {
            check(cudaMemcpyAsync(pageable_destination.data(), device_buffer, bytes,
                                  cudaMemcpyDeviceToHost, stream), "pageable D2H copy");
        });
        benchmark_transfer("d2h_pinned", bytes, copies, stream, [&] {
            check(cudaMemcpyAsync(pinned_destination, device_buffer, bytes,
                                  cudaMemcpyDeviceToHost, stream), "pinned D2H copy");
        });
    }

    std::printf("# checksum\t%llu\n", static_cast<unsigned long long>(checksum));
    check(cudaStreamDestroy(stream), "destroy CUDA stream");
    check(cudaFree(device_buffer), "free device buffer");
    check(cudaFreeHost(pinned_destination), "free pinned destination");
    check(cudaFreeHost(pinned_source), "free pinned source");
    return EXIT_SUCCESS;
}
