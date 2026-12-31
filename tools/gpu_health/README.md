# gpu_health: one command tells a GPU die's health

Tests one die at a time and ends with one line, an exit code and a timestamped JSON report:

```
GPU-HEALTH die 0 Tesla K80 (pci 0000:0a:00.0, serial ...): PASS warnings: ECC is off: ...
```

Exit: `0` PASS, `1` FAIL, `2` could not run (no driver, no such die, die busy), `3` (run_health.sh) self-test failed.

## Build and run

```
make gpu-health                          # build/gpu_health/gpu_health (Linux; CUDA driver dlopen'd, no CUDA headers)
tools/gpu_health/run_health.sh -d 0      # build, fault-injection self-test, then the full run
build/gpu_health/gpu_health -d 0 --quick # just the run, short
build/gpu_health/gpu_health compare OLD.json NEW.json   # what changed on this card
make test-gpu-health                     # host tests (any OS)
make gpu-health-ptx                      # regenerate gh_kernels_ptx.h after editing gh_kernels.cu (nvcc)
```

`-d N` is the CUDA ordinal. `--help` lists every option.

## What it checks

| Part | What | Fails on |
|---|---|---|
| Identity | name, serial, UUID, PCI id, VBIOS, driver, ECC mode, ECC counters, retired pages (NVML, else `nvidia-smi -q`) | ECC double-bit errors since boot, page retirement pending |
| Memory | all free memory but `--reserve` (192 MiB), in chunks: walking 1s and 0s (32 shifts each), own address (+ inverse), seeded random (+ inverse), moving inversions (0, 0x55555555, random) | any mismatch (offset, device address, expected, got and flipped bits are reported) |
| Retention | random data, wait `--retention` minutes (5), re-read | any mismatch |
| Watch | `--watch OFF`: random data, poll the 4 KiB around byte OFF every `--watch-interval` s for `--watch-min` minutes; a changed word is logged with its time and restored | any change |
| Compute | cuBLAS SGEMM 512³, Foundry Q8_0 matvec 4096x2048, Foundry softmax 128x4096, vs a double CPU reference, `--reps` (20) times | over the error bar, or any rep not bit-identical |
| Burn | `--burn` s (60) of 2048³ SGEMM | any result differing from the first |
| Load | SM/memory clocks, temperature, power, throttle reasons sampled every 250 ms (NVML) | warns on HW slowdown / thermal / power brake and 85 C+ |
| Transfer | pinned H2D / D2H, best of 5 x 256 MiB | (compared across reports) |

Warnings never fail a run: ECC off, lifetime ECC counts, retired pages (an earlier error the card already handled),
throttling, heat, other processes.

Error bars: a dot product's element passes when `|gpu - ref| <= (n + c) * 2^-24 * sum|terms|` (the forward error bound
of an f32 sum of n terms); softmax uses a per-element relative bound. The report gives the worst element as a fraction of
its bar.

## Proving the tests can fail

`--inject` flips one bit of one word from the host after a test writes and before it checks (and the watched word
before the first poll). The run passes only if every test reports exactly that word and bit; card faults (ECC, compute)
are warnings there. `run_health.sh` runs it before every full run.

## Safe on a shared machine

Read only towards the card: no clocks, ECC mode, power limits or persistence are ever set (only NVML getters are
resolved). A die with other compute processes is refused unless `--allow-busy`; the tool only ever allocates free memory.

## Reports and history

Reports go to `--out` (`gpu_health_reports/`), named `gpu_health_<serial>_<UTC time>.json`. The `summary` object holds
flat keys (verdict, mismatches, ECC counters, bandwidths, temperatures) that `compare` reads; it flags more errors,
rising ECC or retired-page counters, PASS -> FAIL and bandwidth down more than 10%, and refuses two different cards
(UUID) unless `--force`. Exit: number of regressions > 0 -> 1.

## Files

`gh_main.c` CLI and run order, `gh_mem.c` memory tests, `gh_kernels.cu` their kernels (embedded as `gh_kernels_ptx.h`),
`gh_pattern.h` patterns shared by host and device, `gh_compute.c` compute checks, `gh_smi.c` NVML / nvidia-smi,
`gh_report.c` verdict, JSON and compare, `tests/test_gpu_health.c` host tests.
