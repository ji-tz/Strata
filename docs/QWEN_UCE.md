# Qwen conversation cache and UCE

The main Qwen server and the separate SYCL server can use UCE for extra
host memory. Both support one device and layer splits. The feature is
off by default. Set the variable in the engine process before starting it.

```sh
export STRATA_QWEN_UCE_MIB=1024
```

This example adds 1 GiB to the existing conversation cache. Enable prompt
caching and give the normal conversation cache a positive budget and slot
count. The SYCL server needs an explicit `--conversation-cache-mib` value.
Unset the variable or set it to zero to return to the normal cache.

## SSD settings

Use the usual engine arguments. For example, add these to the serve command
to allow up to 8 GiB of SSD storage and keep eligible snapshots across restarts.

```sh
--conversation-spill-dir /path/to/cache --conversation-spill-mib 8192 --conversation-spill-persist
```

Use a private, writable directory. The disk space floor and the existing
cost rule still apply. A short prompt can cost less to read again than to
save and restore. Use `--conversation-spill-mib 0` for RAM only.

## How a request is handled

The server compares the live session, batch slots, parked conversations,
UCE and disk. A UCE hit must save more tokens than the active session,
a batch slot or the primary RAM cache. It wins a tie with an SSD file.
The engine validates the selected snapshot before restoring it.

The compatibility layer transfers ownership of evicted KV buffers to UCE.
A snapshot that exceeds the primary budget can go directly to UCE when
it fits. UCE charges the stage images, checkpoints and segmented buffers
to its RAM budget. It may release entries to meet the physical RAM floor.

The SSD tier uses the existing Qwen session writer and index. The main
server can write evictions in the background. SYCL writes on the serve
thread and attempts to save eligible live and parked sessions at shutdown.
The UCE memory index itself is process-local.

A layer split uses the `qwen-stages` subdirectory. Each file holds every
stage of one snapshot, including the prefill plan for resuming a checkpoint.
The identity includes the layer ranges and draft placement. Reads use
the running engine's bounds for each stage. Packing a split file needs
temporary memory for a second copy of the snapshot. Under memory pressure
a write can be skipped. Single-stage files keep their existing format.
