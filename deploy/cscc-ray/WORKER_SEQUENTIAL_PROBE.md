# One bounded sequential-read diagnostic after the old Ray session disappeared

New question: the earlier 32-MiB mmap samples showed placement-correlated I/O
delays. This one job tests a different access pattern: GNU dd buffered sequential
reads, not a repeat of EP4 startup or another mount/capacity inventory.
It is not a full-checkpoint throughput measurement. Each worker reads the first
64 MiB of each of the same eight shards, twice. The requested bytes are 512 MiB
per pass, 1 GiB per worker, 4 GiB across the four workers; kernel readahead may
fetch more. dd uses bs=16M count=4 iflag=fullblock of=/dev/null. EOF, nonzero exit,
missing byte counters and timeouts are failures, with no automatic retries.
Both passes are planned, but neither is a controlled cold-cache experiment.
Do not use drop_caches, direct I/O, cache eviction, full model copying or fio
write workloads. This is not an attempt to reproduce ranks by old Ray node IDs.

The program uses the same verified r8 four-GPU WSL helper and uploaded working
directory. It requires the previous successful I/O diagnostic in shared storage,
not its old Ray job/session metadata. It writes only a new results directory.
Set runtime_env.env_vars.PYTHONPATH to `deploy/cscc-ray` (relative to the uploaded
working directory), so remote task deserialization can import the shared
diagnostic helper module. This is not the serving repository PYTHONPATH override.
Four STRICT_SPREAD CPU1/GPU1 bundles provision four GPU workers. Tasks use CPU1,
GPU0, no Torch/vLLM imports or inference; GPU claims still count. Each process
uses its own dd child only. Provisioning waits 180s, worker read deadline is 180s,
each dd gets at most 30s, driver task wait is 240s. Blocking kernel I/O may exceed
userspace cancellation deadlines. Unconfirmed dd termination and cleanup errors
need review; do not blindly resubmit or raise timeouts. The managed Ray session
is not ended by placement-group cleanup.

Each worker saves per-pass cgroup memory/events/CPU throttling/PSI snapshots,
per-file dd timings/byte counts, and child process I/O/wchan/status observations
while a dd remains active. Fast reads may have no useful in-flight sample.
Cgroup counters cover the container, not just dd; process read_bytes=0 does not
prove a cache hit for remote filesystems. This does not observe memory/CPU/H2D
behavior during a full model load, and cannot recover stacks of dead workers.
For those use the previously saved EP4 load-gate traces and stack files.
Ceph is not NFS; nfsiostat does not diagnose Ceph. Missing diagnostic utilities
are recorded, not installed; py-spy permission escalation is not attempted.

Record pod hostnames, pod IPs and Ray Node IDs in new results. They are not
physical node names. Three specific Downward-API-style environment hints are
recorded only if present and remain unverified. If absent, look at each pod's
Scheduled event in the platform to obtain its Kubernetes node (as done earlier
for worker-dpglv -> gpu2). Do not assume IP prefix or slot number is host/rank.
The experiment does not force one worker per physical host or any IP prefix.

After reads, each worker records installed vLLM version, hashes and bounded
source fragments of its loader implementation without importing vLLM/Torch.
The driver inspects checkpoint weight names and file mapping for a hypothetical
linear EP4/TP1/PP1 layout. It reports which files contain each rank's experts and
other tensors; this is NOT actual runtime ownership or per-rank GPU byte counts.
Original checkpoint files are not necessarily rank-specific checkpoint files.
Opening all eight files is not evidence that a rank places the full model in
GPU RAM. Never delete/filter files merely because of their shard index.

After this one attempt, inspect results before choosing any additional test.
Slow dd supports an I/O-access-path issue but does not isolate platform fault
from cache or contention. Fast dd does not exclude mmap/random-read stalls.
Local staging, eager loading, rank0 broadcast and longer timeouts remain separate
interventions; none is enabled here. No serving code, image or formal F1/F2
configuration is changed. Save sequential-probe-state.json and worker-N reports,
then end the idle session when no other work needs it.
