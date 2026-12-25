# ingot — exact model file compression

> **Frozen at 0a4f6099.** Ingot continues at https://github.com/dcherrera/Ingot.

Makes the model files people download smaller, **losslessly**: decoding gives back the exact
original file (same sha256).

- **BF16 safetensors:** ~10.5 bits per weight instead of 16. Format version 3 codes a tensor
  given the tensors that hold the same units (a down_proj column given its neuron's gate and up
  rows; also up, z, out_proj, o_proj): −0.021 bits per weight on Qwen3.8-27B layers 4–7.
  Version 4 (match mode) codes every layer tensor given up to 8 partner units per unit, found by
  a search over the previous layer, a sibling layer, earlier tensors of the same layer and the
  tensor's own earlier rows, including tensors in earlier shards (`--refs`). A layer tensor is
  any 2-D BF16 tensor named `...layers.N.KEY` (also `blocks`, `h`, `layer`), including per-expert
  tensors (`...experts.E.gate_proj.weight`); `--expert-pool` also pools the earlier experts of
  the same layer. Version 5 also takes fused 3-D expert tensors `[experts, rows, cols]` (as the
  matrix `[experts * rows, cols]`) as targets and sources; a file without one is still version 4.
- **GGUF Q8_0:** ~7.9 instead of 8.5. The scales are coded as the BF16 values they came from.
  Version 7 (quant grid) codes a Q8_0 tensor converted from a model released in NVFP4 or MXFP8
  as the release's low-bit values plus one f32 scale per expert; blocks off that grid are coded
  as in mode 3. The encoder finds which tensors qualify. A file without such a tensor is still
  version 2. Measured on Inkling-2-Mini Q8_0 (27.8 GB), round trip exact (whole-file sha256):
  4.75 bits per weight for the whole file (mode 3: 6.75); NVFP4 experts 4.14 (mode 3: 6.52), MX
  experts 6.29 (7.24). One core of a shared Xeon E5440: decode 45 MB/s (mode 3: 50; grid
  tensors 0.91× mode 3), encode 7.3 h (mode 3: 25 min; most of it the per-expert scale search).
- **GGUF K-quants:** a few percent smaller (the scale and code fields are coded).
- **Fine-tunes:** a fine-tune of a model you already have can be stored as a delta against it,
  often a small fraction of the file. Version 6 codes a GGUF Q8_0 fine-tune given its base: each
  differing block's codes as residuals against the base codes rescaled to the block's scale.
  Measured, bits per Q8_0 weight (given base / identical blocks only / no base), round trips exact:

  | Fine-tune (base) | Given | Identical only | No base |
  |---|---|---|---|
  | Nex-N2-mini (Qwen3.5-35B-A3B-Base) | 4.14 | 7.79 | 7.81 |
  | Swift-1.5-Ornith-9B (Ornith-1.5-9B) | 0.45 | 5.26 | 7.86 |
  | Ornith-1.5-9B-uncensored (Ornith-1.5-9B) | 0.66 | 1.84 | 7.86 |
  | harpy-9b (Ornith-1.5-9B) | 1.84 | 4.71 | 7.86 |

  One core of a shared Xeon E5440: decode 25–42 MB/s on the 9B tunes and 15 MB/s on Nex (the
  same 9B file coded with no base: 35 MB/s), encode 7–17 MB/s.

Files decode as a stream: a downloader can rebuild the original while the `.ingot` arrives,
holding only a few MB. Format: [`FORMAT.md`](FORMAT.md).

**IngotTT** is a fixed-rate, exact form of a Tenstorrent Bfp8_b weight artifact (FTTW): each tile's
64 shared exponents become one base byte plus 2-bit offsets when they fit (about 99% of tiles on
real models; the rest keep their raw bytes), about 4.3% off the file. Pantheon expands it to the
original tiles as it uploads them. It lives with the FTTW code it extends:
[`tt/convert/ft_tt_ingottt.h`](../tt/convert/ft_tt_ingottt.h) (tensor format),
[`tt/convert/ft_tt_ingottt_file.h`](../tt/convert/ft_tt_ingottt_file.h) (file), tool
`tt/convert/tools/ft_tt_ingottt` (`encode`, `expand`, `verify --source`), tests
`make -C tt/convert/tests ingottt`.

`ingotts/` holds the IngotTS decoder for training-data shards: our own Zstandard decoder, written
from RFC 8878 ([`ingotts/README.md`](ingotts/README.md)).

## Build and test

```
make -C ingot            # CLI (ingot/build/ingot) + tests
make -C ingot test       # C suites + CLI checks
```

## Convert your own model

```
# a GGUF or safetensors file on disk -> model.gguf.ingot
ingot encode model.gguf

# straight from a download, nothing stored but the .ingot (stdin needs an output name)
curl -sL https://huggingface.co/ORG/REPO/resolve/REV/model.gguf | ingot encode - model.gguf.ingot

# a fine-tune as a delta against the base model the user already has
ingot encode --base base-Q8_0.gguf finetune-Q8_0.gguf

# check it: decode without writing, compare every tensor hash and the file's sha256
ingot verify model.gguf.ingot                  # (+ the original, byte for byte: ... model.gguf)
ingot verify --base base-Q8_0.gguf --check-base finetune-Q8_0.gguf.ingot

# a multi-shard model (version 4): give each shard the shards before it, encode and decode
ingot encode --refs model-00001-of-00002.safetensors model-00002-of-00002.safetensors
ingot decode --refs model-00001-of-00002.safetensors model-00002-of-00002.safetensors.ingot

# get the original back
ingot decode model.gguf.ingot                  # -> model.gguf
curl -sL .../model.gguf.ingot | ingot decode - model.gguf

ingot info model.gguf.ingot                    # sizes per tensor, sha256s, the base it needs
```

Encode adds `.ingot` and decode removes it; give DST to choose the name. An existing default
output is never overwritten. Files are recognised by magic and version, not by name. Encode and
decode show progress on a terminal (`-q` turns it off) and use 4 threads (`-j N`). The usual
errors say what to do: a truncated download, a corrupt file, a missing or wrong base (with the
base's sha256 from the header).

Scripts:
- `scripts/ingot_gguf.sh REPO REV FILE OUTDIR` streams one Hugging Face GGUF through encode and
  verify and checks the rebuilt sha256 against Hugging Face's (`--base FILE` or
  `--base-hf REPO REV FILE` for a delta).
- `scripts/ingot_convert.sh` converts a whole safetensors repo, one shard at a time:

```
ingot/scripts/ingot_convert.sh --rev <commit> Org/Model out/
ingot/scripts/ingot_convert.sh --base-repo Org/Base --base-rev <commit> Org/FineTune out/
```

## Library

| Path | What |
|---|---|
| `core/` | errors, byte inputs (file / pipe / callback), BF16, ggml types, hashes, bit packing, parallel-for, rANS |
| `codec/` | block framing; plain and delta (BF16); the field coder and the Q8_0, K-quant and block-delta coders; one block decoder over all modes |
| `container/` | source layout (safetensors, GGUF), header and directory, streaming encoder and decoder, random-access reader, base set |
| `cli/`, `scripts/` | the `ingot` CLI, converters |

A program that downloads `.ingot` files links `container/ingot_stream.h`. It passes the download
as an `ingot_input` callback and gets the exact file through a write callback. Every tensor hash
and the file's sha256 are checked on the way.
