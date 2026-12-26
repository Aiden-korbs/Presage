#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr std::size_t kMiB = 1024 * 1024;
constexpr std::size_t kIoAlignment = 4096;
constexpr std::size_t kBlockBytes = 1 * kMiB;
constexpr std::size_t kOperationCount = 64;
constexpr std::size_t kPipelineBuffers = 4;
constexpr int kRepeats = 5;

void check_cuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(error));
        std::exit(EXIT_FAILURE);
    }
}

[[noreturn]] void fail_errno(const char* operation) {
    std::fprintf(stderr, "%s: %s\n", operation, std::strerror(errno));
    std::exit(EXIT_FAILURE);
}

void read_block(int fd, void* destination, std::size_t bytes, off_t offset) {
    std::size_t completed = 0;
    while (completed < bytes) {
        const ssize_t count = ::pread(
            fd,
            static_cast<char*>(destination) + completed,
            bytes - completed,
            offset + static_cast<off_t>(completed));
        if (count < 0) {
            if (errno == EINTR) continue;
            fail_errno("O_DIRECT pread");
        }
        if (count == 0) {
            std::fprintf(stderr, "unexpected EOF during O_DIRECT pread\n");
            std::exit(EXIT_FAILURE);
        }
        if (static_cast<std::size_t>(count) < bytes - completed
            && static_cast<std::size_t>(count) % kIoAlignment != 0) {
            std::fprintf(stderr, "O_DIRECT returned a short, unaligned read\n");
            std::exit(EXIT_FAILURE);
        }
        completed += static_cast<std::size_t>(count);
    }
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    if (values.size() % 2 != 0) return values[middle];
    return (values[middle - 1] + values[middle]) / 2.0;
}

double read_only(int fd, std::uint8_t* destination) {
    const auto started = std::chrono::steady_clock::now();
    for (std::size_t operation = 0; operation < kOperationCount; ++operation) {
        read_block(fd, destination + operation * kBlockBytes, kBlockBytes,
                   static_cast<off_t>(operation * kBlockBytes));
    }
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
}

double copy_only(const std::uint8_t* source, std::uint8_t* device,
                 cudaStream_t stream) {
    const auto started = std::chrono::steady_clock::now();
    for (std::size_t operation = 0; operation < kOperationCount; ++operation) {
        check_cuda(cudaMemcpyAsync(
                       device, source + operation * kBlockBytes, kBlockBytes,
                       cudaMemcpyHostToDevice, stream),
                   "enqueue H2D copy");
    }
    check_cuda(cudaStreamSynchronize(stream), "synchronize H2D-only trial");
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
}

double serialized(int fd, std::uint8_t* source, std::uint8_t* device,
                  cudaStream_t stream) {
    const auto started = std::chrono::steady_clock::now();
    for (std::size_t operation = 0; operation < kOperationCount; ++operation) {
        read_block(fd, source + operation * kBlockBytes, kBlockBytes,
                   static_cast<off_t>(operation * kBlockBytes));
    }
    for (std::size_t operation = 0; operation < kOperationCount; ++operation) {
        check_cuda(cudaMemcpyAsync(
                       device, source + operation * kBlockBytes, kBlockBytes,
                       cudaMemcpyHostToDevice, stream),
                   "enqueue serialized H2D copy");
    }
    check_cuda(cudaStreamSynchronize(stream), "synchronize serialized trial");
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
}

double pipelined(int fd, std::uint8_t* const* buffers,
                 cudaEvent_t* pending, bool* has_pending,
                 std::uint8_t* device, cudaStream_t stream) {
    const auto started = std::chrono::steady_clock::now();
    for (std::size_t operation = 0; operation < kOperationCount; ++operation) {
        const std::size_t slot = operation % kPipelineBuffers;
        if (has_pending[slot]) {
            check_cuda(cudaEventSynchronize(pending[slot]),
                       "wait before reusing pinned read buffer");
        }
        read_block(fd, buffers[slot], kBlockBytes,
                   static_cast<off_t>(operation * kBlockBytes));
        check_cuda(cudaMemcpyAsync(
                       device, buffers[slot], kBlockBytes,
                       cudaMemcpyHostToDevice, stream),
                   "enqueue pipelined H2D copy");
        check_cuda(cudaEventRecord(pending[slot], stream),
                   "record pinned-buffer reuse event");
        has_pending[slot] = true;
    }
    check_cuda(cudaStreamSynchronize(stream), "synchronize pipelined trial");
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
}

void print_trial(const char* mode, int repeat, double seconds) {
    const double payload_mib = static_cast<double>(kBlockBytes * kOperationCount) / kMiB;
    std::printf("%s\t%d\t%.6f\t%.2f\n", mode, repeat, seconds,
                payload_mib / seconds);
}

std::string input_path(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--file") == 0) return argv[2];
    std::fprintf(stderr, "usage: %s --file EXISTING_MODEL_OR_EXPERT_FILE\n", argv[0]);
    std::exit(EXIT_FAILURE);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string path = input_path(argc, argv);
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) fail_errno("open input read-only with O_DIRECT");
    struct stat metadata {};
    if (::fstat(fd, &metadata) != 0) fail_errno("stat input file");
    const std::size_t total_bytes = kBlockBytes * kOperationCount;
    if (metadata.st_size < static_cast<off_t>(total_bytes)) {
        std::fprintf(stderr, "input file must contain at least %zu MiB\n",
                     total_bytes / kMiB);
        return EXIT_FAILURE;
    }

    int device_id = 0;
    check_cuda(cudaSetDevice(device_id), "select CUDA device");
    cudaDeviceProp properties{};
    check_cuda(cudaGetDeviceProperties(&properties, device_id),
               "read CUDA device properties");

    std::uint8_t* serial_source = nullptr;
    std::uint8_t* device_buffer = nullptr;
    check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&serial_source), total_bytes,
                             cudaHostAllocPortable),
               "allocate pinned serialized source");
    std::vector<std::uint8_t*> buffers(kPipelineBuffers, nullptr);
    for (std::uint8_t*& buffer : buffers) {
        check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&buffer), kBlockBytes,
                                 cudaHostAllocPortable),
                   "allocate pinned pipeline buffer");
    }
    if (reinterpret_cast<std::uintptr_t>(serial_source) % kIoAlignment != 0) {
        std::fprintf(stderr, "pinned source is not aligned for O_DIRECT\n");
        return EXIT_FAILURE;
    }
    for (const std::uint8_t* buffer : buffers) {
        if (reinterpret_cast<std::uintptr_t>(buffer) % kIoAlignment != 0) {
            std::fprintf(stderr, "pinned pipeline buffer is not aligned for O_DIRECT\n");
            return EXIT_FAILURE;
        }
    }
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&device_buffer), kBlockBytes),
               "allocate device destination");

    cudaStream_t stream{};
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
               "create nonblocking stream");
    cudaEvent_t pending[kPipelineBuffers]{};
    bool has_pending[kPipelineBuffers]{};
    for (cudaEvent_t& event : pending) {
        check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                   "create pinned-buffer reuse event");
    }

    std::printf("# device\t%s\n", properties.name);
    std::printf("# file_bytes\t%lld\n", static_cast<long long>(metadata.st_size));
    std::printf("# transfer_bytes\t%zu\n", total_bytes);
    std::printf("# block_bytes\t%zu\n", kBlockBytes);
    std::printf("# pipeline_buffers\t%zu\n", kPipelineBuffers);
    std::printf("mode\trepeat\tseconds\tpayload_MiB_per_second\n");
    std::vector<double> disk_times;
    std::vector<double> h2d_times;
    std::vector<double> serial_times;
    std::vector<double> pipeline_times;
    disk_times.reserve(kRepeats);
    h2d_times.reserve(kRepeats);
    serial_times.reserve(kRepeats);
    pipeline_times.reserve(kRepeats);
    for (int repeat = 1; repeat <= kRepeats; ++repeat) {
        const double disk = read_only(fd, serial_source);
        const double h2d = copy_only(serial_source, device_buffer, stream);
        const double serial = serialized(fd, serial_source, device_buffer, stream);
        const double pipeline = pipelined(
            fd, buffers.data(), pending, has_pending, device_buffer, stream);
        disk_times.push_back(disk);
        h2d_times.push_back(h2d);
        serial_times.push_back(serial);
        pipeline_times.push_back(pipeline);
        print_trial("direct_read_only", repeat, disk);
        print_trial("h2d_only", repeat, h2d);
        print_trial("serialized_read_then_h2d", repeat, serial);
        print_trial("pipelined_direct_read_h2d", repeat, pipeline);
    }

    const double serial_median = median(serial_times);
    const double pipeline_median = median(pipeline_times);
    std::printf("# median_direct_read_seconds\t%.6f\n", median(disk_times));
    std::printf("# median_h2d_seconds\t%.6f\n", median(h2d_times));
    std::printf("# median_serialized_seconds\t%.6f\n", serial_median);
    std::printf("# median_pipelined_seconds\t%.6f\n", pipeline_median);
    std::printf("# wall_time_reduction_vs_serialized_percent\t%.2f\n",
                100.0 * (serial_median - pipeline_median) / serial_median);

    for (cudaEvent_t event : pending) check_cuda(cudaEventDestroy(event), "destroy event");
    check_cuda(cudaStreamDestroy(stream), "destroy stream");
    check_cuda(cudaFree(device_buffer), "free device buffer");
    for (std::uint8_t* buffer : buffers) {
        check_cuda(cudaFreeHost(buffer), "free pinned pipeline buffer");
    }
    check_cuda(cudaFreeHost(serial_source), "free pinned serialized source");
    ::close(fd);
    return EXIT_SUCCESS;
}
