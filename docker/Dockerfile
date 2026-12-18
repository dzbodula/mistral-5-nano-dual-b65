# Dev image: oneAPI toolkit + matching compute-runtime ocloc for AOT (spir64_gen),
# plus profiling/debug helpers. Build: docker build -t nemochonk-dev:2026.3 docker/
ARG BASE=intel/oneapi-toolkit:2026.3.0-devel-ubuntu26.04
FROM ${BASE}

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        intel-ocloc ninja-build gdb numactl time \
    && rm -rf /var/lib/apt/lists/*

# Fail the build if ocloc cannot target both Battlemage dies.
RUN ocloc compile --help 2>&1 | grep -q bmg-g31 && ocloc compile --help 2>&1 | grep -q bmg-g21
