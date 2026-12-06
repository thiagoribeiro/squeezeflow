// P8.0: CPU read bandwidth over the GGUF head table (277 MB, page cache), for a
// fixed duration. Prints one line per pass: "<t_end_s> <GB/s>" (steady clock,
// seconds since start) so passes can be matched to other activity.
// Usage: p8_bw <threads> <seconds>
#include <sys/mman.h>
#include <fcntl.h>
#include <immintrin.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <omp.h>

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: p8_bw <gguf> <threads> <seconds>\n"); return 2; }
  int fd = open(argv[1], O_RDONLY);
  if (fd < 0) { perror("open"); return 1; }
  const size_t off = 1658155008, span = 276824064 + 4096;  // token_embd.weight, page aligned
  auto* b = (const char*)mmap(nullptr, span, PROT_READ, MAP_SHARED | MAP_POPULATE, fd, off);
  if (b == MAP_FAILED) { perror("mmap"); return 1; }
  const int threads = atoi(argv[2]);
  const double seconds = atof(argv[3]);
  const auto start = std::chrono::steady_clock::now();
  long long sink = 0;
  for (;;) {
    const auto t0 = std::chrono::steady_clock::now();
    __m512i total = _mm512_setzero_si512();
#pragma omp parallel num_threads(threads)
    {
      __m512i s = _mm512_setzero_si512();
#pragma omp for schedule(static)
      for (size_t i = 0; i < span / 64; ++i) s = _mm512_add_epi64(s, _mm512_load_si512(b + i * 64));
#pragma omp critical
      total = _mm512_add_epi64(total, s);
    }
    sink += _mm512_reduce_add_epi64(total);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double at = std::chrono::duration<double>(t1 - start).count();
    printf("%.4f %.2f\n", at, span / ms / 1e6);
    fflush(stdout);
    if (at >= seconds) break;
  }
  fprintf(stderr, "checksum %lld\n", sink);
}
