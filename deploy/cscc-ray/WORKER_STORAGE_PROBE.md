# One read-only worker-storage inventory

Previous evidence: the completed 20261111-164310 file-I/O diagnostic found Ceph
mounts on all four workers. Two workers had slower initial sample reads and
concurrent cgroup I/O pressure; repeated reads converged. CPU quota throttling
did not increase and no memory pressure events were recorded during sampling.
This does not prove the complete earlier engine failure has only one cause.

The next hypothesis is that a suitable non-shared storage path may be available
for a later model-loading control. This job inventories fixed paths and their
mount types, statvfs capacity and permission hints. It does not read checkpoint
payloads, copy a model, allocate CUDA memory, instantiate vLLM, or test writes.
It reads the small checkpoint index and stats eight shard sizes on the driver.
Only the driver writes a new shared results/storage-probe-state.json.

Use the same four-GPU r8 session headers and WSL client preflight as the preceding
file-I/O test. The small bundle can be submitted with --working-dir; no image
rebuild or shared-repository installation is needed. All four one-GPU worker
bundles are reserved STRICT_SPREAD to start and inspect four distinct Ray nodes.
Inspection tasks use one CPU and zero GPU compute. This still occupies four
GPU claims/running workers; use an allowed brief diagnostic window. Ray nodes
are not proven distinct physical hosts. The job does not pin old node IDs.

Provisioning waits at most 180 seconds by default, with one 60-second wait for
the inspection tasks; there are no automatic retries. Blocking kernel calls
are not guaranteed to stop instantly on timeout/cancellation. Only the job's
own placement group/tasks are removed. The managed session remains separate.
If no other work needs it, end that session in the platform after saving results.

The control directory must be the completed four-worker I/O sample. The output
directory must be new and under the shared project's results directory.
Run the eight CPU-only unit tests in the bundle before provisioning a session.
For a network or submission timeout, keep the submission ID and check status;
do not resubmit automatically because the POST may have been accepted.

`inventoried` means only the inventory completed. It does NOT approve model
staging or full inference. tmpfs/ramfs are excluded as memory filesystems;
Ceph/NFS/FUSE are not assumed local. Overlay's backing storage and ephemeral
storage quota cannot be established from its apparent capacity. Even ext4/XFS
do not prove physical locality (a block device can be network backed).
statvfs reports snapshot filesystem space, not guaranteed project/container
quota or available capacity after concurrent jobs. The 1.25x shard-size margin
is only a screening threshold; checkpoint auxiliaries and runtime artifacts
also need space. Permission hints are not an actual write test. Do not stage
models or change loading strategy until these results have been reviewed.

Mount sources/options, environment variables and credentials are deliberately
not collected. Missing directories are recorded without scanning user data.
Inspect the recorded result instead of rerunning the job with identical inputs.
