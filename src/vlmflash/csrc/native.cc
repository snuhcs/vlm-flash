// vlmflash native extension: chunk selection and masked row reads.
//
// Two entry points, both optional accelerations of the pure-Python paths:
//   select_chunks   utility-guided chunk selection (paper Alg. 1)
//   read_rows       O_DIRECT reads of the selected weight rows
//
// The latency table is passed in from Python, so targeting a new device does
// not require recompiling.

#include <torch/extension.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Utility-guided chunk selection (Algorithm 1)
// ---------------------------------------------------------------------------

// values: float32 CPU [n]; window_sizes (rows) with matching window_costs
// (ms). Returns (mask uint8 [n], sum_values, est_cost_ms). The prefix sum
// accumulates in double and stores float32, matching torch.cumsum, so the
// pure-PyTorch path and this one produce identical candidate scores.
std::tuple<torch::Tensor, double, double> select_chunks(
    torch::Tensor values,
    int64_t num_load_rows,
    torch::Tensor window_sizes,
    torch::Tensor window_costs,
    int64_t jump_cap_rows,
    bool cuda_sort) {
  TORCH_CHECK(values.dim() == 1, "values must be 1-D");
  TORCH_CHECK(window_sizes.numel() == window_costs.numel(),
              "window_sizes and window_costs must have equal length");
  TORCH_CHECK(jump_cap_rows >= 1, "jump_cap_rows must be >= 1");
  values = values.to(torch::kCPU, torch::kFloat32).contiguous();
  auto sizes = window_sizes.to(torch::kCPU, torch::kInt64).contiguous();
  auto costs = window_costs.to(torch::kCPU, torch::kFloat64).contiguous();

  const int64_t n = values.numel();
  const float* v = values.data_ptr<float>();
  const int64_t* sz_ptr = sizes.data_ptr<int64_t>();
  const double* cost_ptr = costs.data_ptr<double>();

  auto mask = torch::zeros({n}, torch::kUInt8);
  if (num_load_rows <= 0 || n == 0) {
    return {mask, 0.0, 0.0};
  }

  // Prefix sums: double accumulator, float32 storage (= torch.cumsum).
  std::vector<float> cumsum(static_cast<size_t>(n) + 1);
  cumsum[0] = 0.0f;
  double acc = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    acc += v[i];
    cumsum[i + 1] = static_cast<float>(acc);
  }

  struct Cand {
    int64_t start, size;
  };
  std::vector<Cand> cands;
  std::vector<float> scores;
  for (int64_t w = 0; w < sizes.numel(); ++w) {
    const int64_t sz = sz_ptr[w];
    TORCH_CHECK(sz >= 1, "window sizes must be >= 1 row");
    if (sz > n) break;
    const float cost = static_cast<float>(cost_ptr[w]);
    TORCH_CHECK(cost > 0.0f, "window costs must be positive");
    const int64_t stride = std::min<int64_t>(sz, jump_cap_rows);
    for (int64_t s = 0; s + sz <= n; s += stride) {
      scores.push_back((cumsum[s + sz] - cumsum[s]) / cost);
      cands.push_back({s, sz});
    }
  }
  if (cands.empty()) {
    return {mask, 0.0, 0.0};
  }

  auto score_t = torch::from_blob(scores.data(),
                                  {static_cast<int64_t>(scores.size())},
                                  torch::kFloat32);
  if (cuda_sort && torch::cuda::is_available()) {
    score_t = score_t.to(torch::kCUDA);
  }
  auto order = std::get<1>(torch::sort(score_t, /*stable=*/true, /*dim=*/0,
                                       /*descending=*/true))
                   .to(torch::kCPU)
                   .contiguous();
  const int64_t* ord = order.data_ptr<int64_t>();

  uint8_t* m = mask.data_ptr<uint8_t>();
  double est_cost = 0.0;
  int64_t leftover = num_load_rows;
  for (int64_t i = 0; i < order.numel() && leftover > 0; ++i) {
    const Cand& c = cands[ord[i]];
    if (c.size > leftover) continue;
    bool overlap = false;
    for (int64_t x = c.start; x < c.start + c.size; ++x) {
      if (m[x]) {
        overlap = true;
        break;
      }
    }
    if (overlap) continue;
    std::memset(m + c.start, 1, c.size);
    leftover -= c.size;
    // Recover the window's cost from its size (sizes are unique per sweep).
    for (int64_t w = 0; w < sizes.numel(); ++w) {
      if (sz_ptr[w] == c.size) {
        est_cost += cost_ptr[w];
        break;
      }
    }
  }

  double sum_values = 0.0;
  for (int64_t i = 0; i < n; ++i) {
    if (m[i]) sum_values += v[i];
  }
  return {mask, sum_values, est_cost};
}

// ---------------------------------------------------------------------------
// Masked row reads (flash-offloaded weights)
// ---------------------------------------------------------------------------

// O_DIRECT requires the file offset, the length and the buffer address to be
// multiples of the device's logical block size. Hardcoding a conservative
// 4096 makes every read whose size is not a multiple of 4 KB take the slow
// bounce-buffer path, so ask the device what it actually needs.
int64_t logical_block_size(const std::string& path) {
  struct stat st;
  if (::stat(path.c_str(), &st) != 0) return 4096;
  const unsigned maj = major(st.st_dev), min = minor(st.st_dev);
  for (const char* fmt : {"/sys/dev/block/%u:%u/queue/logical_block_size",
                          "/sys/dev/block/%u:%u/../queue/logical_block_size"}) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), fmt, maj, min);
    std::ifstream f(buf);
    int64_t v = 0;
    if (f && (f >> v) && v >= 512 && (v & (v - 1)) == 0) return v;
  }
  return 4096;
}

// Staging buffer for CPU-target reads, reused so the pages stay faulted in.
//
// The returned tensor is a view into it, so the next read on the same thread
// overwrites the previous result, so clone what you need to keep. CUDA targets
// get a device copy instead and are unaffected.
class StagingBuffer {
 public:
  void* Get(size_t nbytes, size_t alignment) {
    if (nbytes <= capacity_ && alignment <= alignment_) return ptr_;
    void* fresh = nullptr;
    if (posix_memalign(&fresh, alignment, nbytes) != 0) throw std::bad_alloc();
    free(ptr_);
    ptr_ = fresh;
    capacity_ = nbytes;
    alignment_ = alignment;
    return ptr_;
  }
  ~StagingBuffer() { free(ptr_); }

 private:
  void* ptr_ = nullptr;
  size_t capacity_ = 0;
  size_t alignment_ = 0;
};

struct FdGuard {
  int fd;
  ~FdGuard() {
    if (fd >= 0) ::close(fd);
  }
};

struct ThreadJoiner {
  std::vector<std::thread>& threads;
  ~ThreadJoiner() {
    for (auto& t : threads) {
      if (t.joinable()) t.join();
    }
  }
};

struct ReadTask {
  int64_t file_off;
  int64_t len;
  int64_t dest_off;
};

void pread_full(int fd, uint8_t* dst, int64_t len, int64_t off,
                int64_t min_needed, bool direct, int64_t block) {
  int64_t done = 0;
  while (done < len) {
    ssize_t r = ::pread(fd, dst + done, len - done, off + done);
    if (r < 0) {
      // strerror returns a shared static buffer, and these run on reader threads.
      throw std::runtime_error(
          "pread failed: " + std::system_category().message(errno));
    }
    if (r == 0) {  // EOF: acceptable only past the bytes we actually need
      if (done >= min_needed) return;
      throw std::runtime_error("pread hit EOF before the requested rows");
    }
    done += r;
    // Under O_DIRECT a continuation pread must stay block-aligned, and a
    // mid-file short read that breaks alignment cannot be retried directly.
    if (direct && done < len && done >= min_needed) return;
    if (direct && done < len && done % block != 0) {
      throw std::runtime_error(
          "unaligned short read under O_DIRECT; rerun with try_direct=false");
    }
  }
}

class AlignedScratch {
 public:
  // Aligned to the device's block size, not a fixed 4096: a larger block
  // would make pread reject the buffer.
  uint8_t* get(size_t size, size_t alignment) {
    if (size > size_ || alignment > alignment_) {
      free(buf_);
      if (posix_memalign(reinterpret_cast<void**>(&buf_), alignment, size) != 0) {
        buf_ = nullptr;
        size_ = 0;
        alignment_ = 0;
        throw std::bad_alloc();
      }
      size_ = size;
      alignment_ = alignment;
    }
    return buf_;
  }
  ~AlignedScratch() { free(buf_); }

 private:
  uint8_t* buf_ = nullptr;
  size_t size_ = 0;
  size_t alignment_ = 0;
};

void run_read_tasks(int fd, const std::vector<ReadTask>& tasks, uint8_t* dest,
                    bool direct, int64_t block, size_t begin, size_t step,
                    std::atomic<bool>& failed, std::string& errmsg,
                    std::mutex& errmu) {
  thread_local AlignedScratch scratch;
  try {
    for (size_t i = begin; i < tasks.size(); i += step) {
      if (failed.load(std::memory_order_relaxed)) return;
      const ReadTask& t = tasks[i];
      uint8_t* out = dest + t.dest_off;
      if (!direct) {
        pread_full(fd, out, t.len, t.file_off, t.len, false, block);
        continue;
      }
      const int64_t aoff = t.file_off & ~(block - 1);
      const int64_t lead = t.file_off - aoff;
      const int64_t alen = ((lead + t.len + block - 1) / block) * block;
      const bool dest_aligned =
          reinterpret_cast<uintptr_t>(out) % block == 0;
      if (lead == 0 && alen == t.len && dest_aligned) {
        pread_full(fd, out, t.len, t.file_off, t.len, true, block);
      } else {
        uint8_t* tmp = scratch.get(alen, static_cast<size_t>(block));
        pread_full(fd, tmp, alen, aoff, lead + t.len, true, block);
        std::memcpy(out, tmp + lead, t.len);
      }
    }
  } catch (const std::exception& e) {
    std::lock_guard<std::mutex> lock(errmu);
    if (!failed.exchange(true)) errmsg = e.what();
  }
}

// mask: bool/uint8 CPU [num_rows]; the file is a raw row-major blob of
// num_rows rows of row_bytes each (no header). Returns (uint8 tensor
// [num_selected, row_bytes] on `device`, io_us, upload_us, used_direct).
std::tuple<torch::Tensor, double, double, bool> read_rows(
    const std::string& path,
    torch::Tensor mask,
    int64_t row_bytes,
    const std::string& device,
    int64_t num_threads,
    int64_t max_read_bytes,
    bool try_direct) {
  TORCH_CHECK(row_bytes > 0, "row_bytes must be positive");
  TORCH_CHECK(num_threads >= 1, "num_threads must be >= 1");
  TORCH_CHECK(max_read_bytes >= 4096, "max_read_bytes must be >= 4096");
  mask = mask.to(torch::kCPU, torch::kBool).contiguous();
  const bool* mp = mask.data_ptr<bool>();
  const int64_t n = mask.numel();

  // Run-length encode the mask into contiguous row ranges, then split
  // ranges into bounded tasks so threads share large reads.
  std::vector<ReadTask> tasks;
  int64_t selected = 0;
  for (int64_t i = 0; i < n;) {
    if (!mp[i]) {
      ++i;
      continue;
    }
    int64_t j = i;
    while (j < n && mp[j]) ++j;
    int64_t run_off = i * row_bytes;
    int64_t run_len = (j - i) * row_bytes;
    int64_t dest_off = selected * row_bytes;
    for (int64_t k = 0; k < run_len; k += max_read_bytes) {
      const int64_t len = std::min(max_read_bytes, run_len - k);
      tasks.push_back({run_off + k, len, dest_off + k});
    }
    selected += j - i;
    i = j;
  }

  const torch::Device target(device);
  const bool to_cuda = target.is_cuda();
  const int64_t block = try_direct ? logical_block_size(path) : 512;

  // O_DIRECT can only read straight into the destination when that address is
  // block-aligned. Torch's CPU allocator only promises 64 bytes, which would
  // send every read through the bounce buffer and an extra memcpy, so
  // allocate the staging buffer aligned. Pinned memory is already page
  // aligned, so the CUDA path can use the normal allocator.
  torch::Tensor staging;
  if (to_cuda && torch::cuda::is_available()) {
    staging = torch::empty({selected, row_bytes},
                           torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true));
  } else if (selected > 0) {
    thread_local StagingBuffer reusable;
    void* raw = reusable.Get(static_cast<size_t>(selected) * row_bytes,
                             static_cast<size_t>(block));
    staging = torch::from_blob(raw, {selected, row_bytes},
                               torch::TensorOptions().dtype(torch::kUInt8));
  } else {
    staging = torch::empty({0, row_bytes}, torch::TensorOptions().dtype(torch::kUInt8));
  }

  double io_us = 0.0, upload_us = 0.0;
  bool used_direct = false;
  if (selected > 0) {
    int flags = O_RDONLY;
    bool direct_requested = false;
#ifdef O_DIRECT
    if (try_direct) {
      flags |= O_DIRECT;
      direct_requested = true;
    }
#endif
    int fd = ::open(path.c_str(), flags);
    if (fd < 0 && direct_requested) {
      fd = ::open(path.c_str(), O_RDONLY);  // e.g. tmpfs/overlayfs: no O_DIRECT
    } else if (fd >= 0 && direct_requested) {
      used_direct = true;
    }
    if (fd < 0) {
      throw std::runtime_error("open(" + path + ") failed: " +
                               std::system_category().message(errno));
    }

    FdGuard fd_guard{fd};
    py::gil_scoped_release release;
    auto t0 = std::chrono::high_resolution_clock::now();
    std::atomic<bool> failed{false};
    std::string errmsg;
    std::mutex errmu;
    const size_t nthreads =
        std::min<size_t>(num_threads, std::max<size_t>(tasks.size(), 1));
    uint8_t* dest = staging.data_ptr<uint8_t>();
    {
      std::vector<std::thread> threads;
      ThreadJoiner joiner{threads};
      threads.reserve(nthreads);
      for (size_t t = 0; t < nthreads; ++t) {
        threads.emplace_back(run_read_tasks, fd, std::cref(tasks), dest,
                             used_direct, block, t, nthreads,
                             std::ref(failed), std::ref(errmsg),
                             std::ref(errmu));
      }
    }
    if (failed.load()) {
      throw std::runtime_error("read_rows: " + errmsg);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    io_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  }

  torch::Tensor result = staging;
  if (to_cuda) {
    auto t2 = std::chrono::high_resolution_clock::now();
    result = staging.to(target);
    auto t3 = std::chrono::high_resolution_clock::now();
    upload_us = std::chrono::duration<double, std::micro>(t3 - t2).count();
  }
  return {result, io_us, upload_us, used_direct};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "vlmflash native kernels: chunk selection + O_DIRECT row reads";
  m.def("select_chunks", &select_chunks, py::arg("values"),
        py::arg("num_load_rows"), py::arg("window_sizes"),
        py::arg("window_costs"), py::arg("jump_cap_rows"),
        py::arg("cuda_sort") = true);
  m.def("read_rows", &read_rows, py::arg("path"), py::arg("mask"),
        py::arg("row_bytes"), py::arg("device") = "cpu",
        py::arg("num_threads") = 8, py::arg("max_read_bytes") = 768 * 1024,
        py::arg("try_direct") = true);
}
