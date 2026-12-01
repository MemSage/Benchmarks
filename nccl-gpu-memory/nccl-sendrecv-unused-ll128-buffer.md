# NCCL: send/recv connections allocate an LL128 buffer their kernels never use

[← nccl-gpu-memory](README.md) · [All results](../README.md)

## Part 1: Problem analysis

| | |
|---|---|
| Category | NCCL GPU memory |
| Application | NCCL 2.32.3 at `3e46c089` (`master`), built from source |
| Upstream report | [NVIDIA/nccl#2540](https://github.com/NVIDIA/nccl/issues/2540), open |
| Fix / control | [PR #2546](https://github.com/NVIDIA/nccl/pull/2546), open (one commit, `7cf22ca4`, on `3e46c089`) |
| MemSage status | Reported |

### Summary

Each P2P connection has one receive block with LL, LL128 and Simple slices. The send/recv kernel uses
only LL and Simple, so a connection that exists for `ncclSend`/`ncclRecv` never touches its LL128 slice,
yet NCCL 2.32.3 allocates it: 4 MiB of every receive block (10 MiB instead of 6 MiB in P2P write mode,
6 MiB instead of 2 MiB in read mode). With two ranks on one GPU, the first exchange adds 24 MiB per rank
to NCCL's memory against 16 MiB with the fix. The issue's example, all-to-all on 8 H100s with 32
channels per peer, comes to 896 MiB of LL128 slices per GPU (a calculation, not measured here).

### Root cause

`p2pRecvSetup` (`src/transport/p2p.cc:490-495`) sizes every receive block for all three protocols: a
4,096 B header, LL 524,288 B, LL128 4,915,200 B and Simple 4,194,304 B in write mode, rounded up to
2 MiB: 10 MiB. A send/recv connection can only run LL or Simple. PR #2546 decides
`noLL128 = (graph == NULL && connIndex == 1)` in `p2pSendSetup`/`p2pRecvSetup`, publishes it to the
peer, and skips the slice; `NCCL_P2P_SENDRECV_LL128_BUFFERS=1` restores the old layout.

### Reproduction

- Two ranks of one communicator, both on one GPU (`NCCL_MULTI_RANK_GPU_ENABLE=1`). Each of 8 steps is a
  local training step (a `Linear(512, 512)` with SGD) and one `batch_isend_irecv` of 16 MiB each way; no
  collective runs, so every connection is a send/recv one (2 channels per peer).
- Variants: `bug` (`3e46c089`), `fixed` (the PR) and `fixed-restored` (the fixed build with
  `NCCL_P2P_SENDRECV_LL128_BUFFERS=1`). Settings: P2P write (primary) and read
  (`NCCL_P2P_READ_ENABLE=1`).
- Hardware and runtime: NVIDIA RTX PRO 4500 Blackwell (32 GB), torch 2.11.0+cu130, CPython 3.12.7.

### Measured impact

Measured without MemSage; 18 of 18 launches as expected, identical in every repeat and on both ranks.

| Setting | Variant | P2P buffers per rank | `ncclCommMemStats` at the first exchange | NVML external |
|---|---|---|---|---|
| write | bug | 2, 2, 10, 10 MiB | +24 MiB | +110 MiB |
| write | fixed | 2, 2, 6, 6 MiB | +16 MiB | +102 MiB |
| write | fixed-restored | 2, 2, 10, 10 MiB | +24 MiB | +110 MiB |
| read | bug | 6, 6, 6, 6 MiB | +24 MiB | +110 MiB |
| read | fixed | 2, 2, 6, 6 MiB | +16 MiB | +102 MiB |
| read | fixed-restored | 6, 6, 6, 6 MiB | +24 MiB | +110 MiB |

The difference, 8 MiB per rank, is exactly the two LL128 slices; the communicator holds 388 MiB from
init in every variant. The `fixed-restored` rows show the drop comes from the patch's layout decision.

### Limitations

- Two ranks on one GPU, one peer each, two channels per peer; the issue's 896 MiB example cannot be
  run on this host.
- The fix is an open PR; collective connections (#2548) are a separate case.

## Part 2: MemSage report

### Verdict

**Reported.** `memsage preflight --torch` charges 412.0 MiB per rank of GPU memory outside PyTorch's
allocator to NCCL, 20.0 MiB of it in 2 receive blocks at `ncclP2pAllocateShareableBuffer`
(`transport/p2p.cc:231`) under `p2pRecvProxySetup`: 10 MiB each, the LL128-sized layout, for a job that
only runs send/recv. It gives no warning, because one run does not show that the slices are unused.
`memsage run --torch` was not run: these blocks are allocated once.

### How it was run

P2P write mode, two ranks on one GPU. `memsage preflight --torch` on the bug, one launch on 2026-11-22.

| | |
|---|---|
| MemSage build | `5efbc4f3` (1.0.0, a MemSage development build) |
| Python | CPython 3.12.7 |
| PyTorch | 2.11.0+cu130 |
| NCCL | 2.32.3 at `3e46c089` |
| GPU | NVIDIA RTX PRO 4500 Blackwell, 32 GB; two ranks on one GPU |

### memsage run report

Not run for this case.

### memsage preflight report

`memsage preflight --torch` on the bug, MemSage `5efbc4f3`, 2026-11-22. Rank 0's full report, as
printed by `memsage report` on its capture (rank 1's is the same).

```text
preflight: no findings
  Model bound automatically: Linear and SGD (custom loop).
  [skip] Requested optimizations that did not run
      No optimization this check can observe was requested.
      Checked over 5 steps (2.2 s).
      Not checked: requested optimizations — the model's readable configuration requests no optimization this check can observe.
      note: torch 2.11.0+cu130 was observed, but the check was tested with torch 2.14.
  [info] GPU memory outside the PyTorch allocator
      Outside the PyTorch allocator at step 5 (rank 0): NCCL 412.0 MiB, libcublas.so.13 16.3 MiB; not growing.
      Outside the allocator at step 5, rank 0 cuda:0: NCCL 412.0 MiB (1 communicator in the registry; survival judged), PyTorch other 0.0 MiB, libcublas.so.13 16.3 MiB.
      Where it was allocated:
        NCCL 128.0 MiB in 64 allocations at initChannel (channel.cc:44) <- setupChannel (init.cc:986) <- initTransportsRank (init.cc:1814)
        NCCL 128.0 MiB in 64 allocations at initChannel (channel.cc:48) <- setupChannel (init.cc:986) <- initTransportsRank (init.cc:1814)
        NCCL 128.0 MiB in 64 allocations at initChannel (channel.cc:60) <- setupChannel (init.cc:986) <- initTransportsRank (init.cc:1814)
        NCCL 20.0 MiB in 2 allocations at ncclP2pAllocateShareableBuffer (transport/p2p.cc:231) <- p2pRecvProxySetup (transport/p2p.cc:728) <- proxyProgressAsync (proxy.cc:1633)
        NCCL 4.0 MiB in 2 allocations at ncclP2pAllocateShareableBuffer (transport/p2p.cc:231) <- p2pSendProxySetup (transport/p2p.cc:711) <- proxyProgressAsync (proxy.cc:1633)
        NCCL 2.0 MiB in 1 allocation at devCommSetup (init.cc:725) <- initTransportsRank (init.cc:1952) <- ncclCommInitRankFunc (init.cc:2196)
        NCCL 2.0 MiB in 1 allocation at devCommSetup (init.cc:727) <- initTransportsRank (init.cc:1952) <- ncclCommInitRankFunc (init.cc:2196)
        libcublas.so.13 8.0 MiB in 1 allocation at libcublas.so.13+0x5b45ee <- libcublas.so.13+0x585c43 <- libcublas.so.13+0x5c38d3
        libcublas.so.13 8.0 MiB in 1 allocation at libcublas.so.13+0x5b45ee <- libcublas.so.13+0x585c43 <- libcublas.so.13+0x5c38d3
        libcublas.so.13 0.3 MiB in 4 more allocations elsewhere (see --json)
      Checked over 5 steps (2.2 s).
      Informational: the ledger's coverage was incomplete (coverage_reasons in --json).
      note: rank 0: 4 VMM imported objects stayed open over the window on cuda:0 (long-lived sharing keeps its handles)
  [pass] GPU memory freed only by garbage collection
      No step left GPU memory that only garbage collection freed (floor 1.0 MiB).
      Checked over 5 steps (2.2 s).
      note: MemSage ran a garbage collection at every step boundary of the window (5 in all, 0.38 s per process); those steps ran with this memory freed

memsage · torch preflight · snapshot · process-3069918-51968367f975 · overhead not measured
────────────────────────────────────────────────────────────────────────────
NO VERDICT  fixed --steps window
GPU peak and allocation sites recorded

CPU MEMORY
  Not recorded by the training capture.

GPU MEMORY
  GPU 0 peak      55.4 MiB          tracked peak 55.4 MiB at step 2 in forward; by category below, from B's peak, built
                                    from step 2; the peak is the highest bytes at an analysed point on this device;
                                    devices are never summed
    INPUT         32.1 MiB          58% of the tracked peak
    AUTOGRAD      9.1 MiB           16% of the tracked peak
    ACTIVATION    9.1 MiB           16% of the tracked peak
    TEMPORARY     4.0 MiB           7% of the tracked peak
    PARAMETER     1.0 MiB           2% of the tracked peak
    call site     16.0 MiB          main:132 <- <module>:181; INPUT; 29% of the tracked peak; from B's peak, built from
                                    step 2
    call site     16.0 MiB          main:133 <- <module>:181; INPUT; 29% of the tracked peak
    call site     9.1 MiB           AddmmBackward0 ← Linear.forward:134 (torch) <- main:142 <- <module>:181; AUTOGRAD;
                                    16% of the tracked peak
    call site     9.1 MiB           Linear.forward:134 (torch) <- main:142 <- <module>:181; ACTIVATION; 16% of the
                                    tracked peak
    call site     4.0 MiB           main:155 <- <module>:181; TEMPORARY; 7% of the tracked peak
    other sites   1.2 MiB           2% of the tracked peak
  cuda:0 outside the step
                  42.5 MiB          tracked requested bytes, not in the step peaks; setup 42.5 MiB (until the first
                                    training signal; includes step 1's forward); setup's call sites not known (step 1's
                                    recorded peak, 51.5 MiB, is not setup's)

EVIDENCE  observed
  allocation site step 1 · nccl/nccl-sendrecv-unused-ll128-buffer/scenario.py:142 in main
                  9.1 MiB (partial: partial from arming)
                                    2 blocks, most often 8.1 MiB (1 of them); allocated since the recording started
                                    before the first optimizer step, still live at the step-1 optimizer post-hook,
                                    process-wide; partial from arming
  1 more recorded entries with --verbose

COVERAGE
  allocation sites measured for 5 steps; of the 5 kept in the record: 4 covered, 1 partial from arming, 0 not covered; 1
  shown, 0 of 16 MiB or more not shown (display limit 3), 4 below 16 MiB, 0 dropped from the record (64-step cap)
  lineage not collected (peak copies, copy checks, view pins, live storages); add --gpu-capture

NEXT
  → inspect the capture's detail
    memsage report <capture> --verbose
    machine-readable: memsage report <capture> --json
    check whether growth continues in a long run (command template): memsage run --torch <your training command>

Snapshot only. Diagnostic overhead is not measured here; it is diagnostic cost, not model memory, and this result does
not predict that the run will exhaust GPU memory.

Configuration bytes, read at close: step limit, after step 5
  trainable parameters, fp32 on cuda:0: 1.0 MiB (2 tensors)
    of which outside the bound optimizers: none
  frozen parameters: none
  gradients on frozen parameters: none
  optimizer state: none
  storage bytes per device, each counted once; read in 0.00 s (sort 0.00 s), 2 items

captured processes: recorded
       pid     ppid kind         peak    at exit  state  command
   3069918  3069909 root      1.1 GiB    1.0 GiB  complete  <path>...
c10 CPU and pinned allocations are also present in the host stream

analyses of pid 3069918 (root):

=== MemSage delayed-free report ===
delayed-free conclusions unavailable(not_managed): big blocks are recorded where the allocator put them, so their accesses are not probed

=== MemSage peak-memory contributors ===
(who was present at the highest RSS observed - co-residency,
 not confirmed waste; see each entry's note for what, if
 anything, was actually observed about its access)
peak RSS observed: 1812 MiB
#1 allocated at distributed_c10d.py:2253 in _new_process_group_helper <- distributed_c10d.py:1838 in init_process_group <- c10d_logger.py:97 in wrapper  (native buffer, 117.1 MiB, still allocated at report time)
   access coverage incomplete: big blocks are not managed, so their accesses are not probed
#2 allocated at distributed_c10d.py:2253 in _new_process_group_helper <- distributed_c10d.py:1838 in init_process_group <- c10d_logger.py:97 in wrapper  (native buffer, 116.5 MiB, still allocated at report time)
   access coverage incomplete: big blocks are not managed, so their accesses are not probed
#3 allocated at distributed_c10d.py:2253 in _new_process_group_helper <- distributed_c10d.py:1838 in init_process_group <- c10d_logger.py:97 in wrapper  (native buffer, 57.8 MiB, still allocated at report time)
   access coverage incomplete: big blocks are not managed, so their accesses are not probed
#4 allocated at live_facts.py:1020 in attach_production <- live_facts.py:2054 in attach_cuda <- live_facts.py:2294 in initialize  (native buffer, 32.0 MiB, freed)
   access coverage incomplete: big blocks are not managed, so their accesses are not probed
#5 allocated at scenario.py:142 in main <- scenario.py:181 in <module>  (native buffer, 25.9 MiB, still allocated at report time)
   access coverage incomplete: big blocks are not managed, so their accesses are not probed
#6 allocated at scenario.py:142 in main <- scenario.py:181 in <module>  (native buffer, 25.6 MiB, still allocated at report time)
   access coverage incomplete: big blocks are not managed, so their accesses are not probed
#7 allocated at live_facts.py:1020 in attach_production <- live_facts.py:2054 in attach_cuda <- live_facts.py:2294 in initialize  (native buffer, 24.0 MiB, freed)
   access coverage incomplete: big blocks are not managed, so their accesses are not probed
#8 allocated at learning_signal.py:525 in _before <- learning_signal.py:442 in hook <- exclusion.py:55 in wrapper  (native buffer, 21.8 MiB, still allocated at report time)
   access coverage incomplete: big blocks are not managed, so their accesses are not probed
#9 allocated at learning_signal.py:525 in _before <- learning_signal.py:442 in hook <- exclusion.py:55 in wrapper  (native buffer, 21.6 MiB, still allocated at report time)
   access coverage incomplete: big blocks are not managed, so their accesses are not probed
#10 allocated at live_facts.py:1020 in attach_production <- live_facts.py:2054 in attach_cuda <- live_facts.py:2294 in initialize  (native buffer, 20.0 MiB, still allocated at report time)
   access coverage incomplete: big blocks are not managed, so their accesses are not probed
[memsage] delayed-free details written to <capture>/capture/allocations.bin.delayed_free.json
P13 metadata tax: what instances cost before they carry anything
  per-instance costs measured on this interpreter (2000 instances per shape, spread 1.7%), not modelled:
  sys.getsizeof cannot see the inline attribute values on 3.11+, so it is reported
  as the object column and is a floor, never the cost.
  covered heap: 48.0 MiB over 295,372 GC-tracked objects, 3% of RSS.
  Untracked builtins (int, str, bytes, untracked tuples and dicts) and non-GC native
  objects are outside that, and are not estimated: there is no sample of them to extrapolate.
  11,791 instances belong to types wider than the interpreter's own layout
  explains, so C code laid them out: no cost figure here, and __slots__ is not available to them.
Retention screening: 0 site(s) with an unexplained residual, 0 clean, 9 sample(s), 0 candidate death(s)
  precision: REDUCED_PRECISION (polling_only)
  note: screened population: big-object registry owners only (allocations at or above the big-object threshold, default 16 MiB)
  limit: polling evidence only: a residual proves the holder is not traversable, never that it is native

=== MemSage holders ===
Coverage: partial
```

Key lines:

- `[info] GPU memory outside the PyTorch allocator`: `NCCL 412.0 MiB ... not growing` (432,013,312 B:
  the communicator's 388 MiB plus 24 MiB, the same as `ncclCommMemStats`).
- `NCCL 20.0 MiB in 2 allocations at ncclP2pAllocateShareableBuffer (transport/p2p.cc:231) <-
  p2pRecvProxySetup`: two 10 MiB receive blocks.
- `NCCL 4.0 MiB in 2 allocations at ... p2pSendProxySetup`: the send blocks, 2 MiB each, for scale.
- `preflight: no findings`.

### How MemSage points to the problem

The report breaks NCCL's memory down by allocation site and shows the send/recv receive blocks at
`p2pRecvProxySetup` as 10 MiB each (20.0 MiB in 2), against 2 MiB for the send blocks. For a job that
only runs send/recv, whose kernels use LL and Simple, a 10 MiB receive block is the LL128-sized layout;
that leads to the per-protocol sizing in `p2pRecvSetup` that PR #2546 changes. The report does not
itself say which slices a kernel can use.
