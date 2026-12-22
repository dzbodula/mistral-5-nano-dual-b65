// keepcomp.so: keeps Intel's GPU memory compression on when one process uses two cards.
// At start the driver (compute-runtime 26.x) shares one small buffer from the first card with the second. If that works it stores ALL card memory uncompressed, even memory
// that the other card never touches, unless the Linux kernel can decompress while it maps memory (it tries that at start; 7.0 can't). Reading weights is then 7 to 27 % slower on an Arc Pro B65.
// This library refuses that one probe (the first import of a buffer of 64 KB or less) and nothing else. Memory that another card does read MUST be allocated uncompressed by the
// program itself (ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_UNCOMPRESSED); B-Line does that for its mailboxes. Use with NEOReadDebugKeys=1 ForceZeDeviceCanAccessPerReturnValue=1.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <drm/drm.h>
#include <errno.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
int ioctl(int fd, unsigned long req, ...) {
  static int (*real)(int, unsigned long, ...);
  static atomic_int seen;
  va_list ap; va_start(ap, req); void *arg = va_arg(ap, void *); va_end(ap);
  if (!real) real = (int (*)(int, unsigned long, ...))dlsym(RTLD_NEXT, "ioctl");
  if (req == DRM_IOCTL_PRIME_FD_TO_HANDLE && !atomic_load(&seen)) {
    const off_t n = lseek(((struct drm_prime_handle *)arg)->fd, 0, SEEK_END);
    if (!atomic_exchange(&seen, 1) && n >= 0 && n <= 65536) {
      if (getenv("KEEPCOMP_LOG")) fprintf(stderr, "keepcomp: refused the driver's peer probe (%ld bytes): compression stays on\n", (long)n);
      errno = EINVAL;
      return -1;
    }
  }
  return real(fd, req, arg);
}
