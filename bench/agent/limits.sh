# Read by every bash the harness starts (BASH_ENV). Models write endless loops now and then: one that kept adding to a list took 28 GB here, and
# Linux started killing other programs. So whatever a model runs gets a memory cap per process, and if the machine does run short, Linux picks
# these programs first.
echo 1000 > /proc/self/oom_score_adj
[ -n "$AGENT_BENCH_MEMORY_KB" ] && ulimit -v "$AGENT_BENCH_MEMORY_KB"
