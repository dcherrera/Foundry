# ingotts — IngotTS Zstandard decoder

IngotTS ("text shards") is the Ingot format for training data: documents packed into 1-4 MB blocks, each block
one Zstandard frame, so a trainer decodes only the block it needs. This directory holds the decoder that reads
those frames.

It is our own decoder, written from the Zstandard format specification,
[RFC 8878](https://www.rfc-editor.org/rfc/rfc8878). No code from the reference implementation is used, linked
or vendored. Shards are written by the `zstd` command-line tool at import time; the tool is not part of Foundry.

## What it decodes

The whole frame format: frame and block headers; raw, RLE and compressed blocks; Huffman literals (1 or 4
streams, treeless reuse); FSE sequences (predefined, RLE, described and repeat tables); repeat offsets;
XXH64 content checksums; skippable and concatenated frames; formatted dictionaries (ID, entropy tables, repeat
offsets, content) and raw-content dictionaries. One-shot: the whole output goes to one caller buffer.

Corrupt input returns a negative `ITS_ZSTD_E*` code; the decoder never reads or writes outside the buffers it
is given. Windows above 2 GiB are refused by default (`its_zstd_ctx_set_window_log`).

```c
its_zstd_ctx *ctx = its_zstd_ctx_new();
its_zstd_dict *dict = NULL;                      /* optional: its_zstd_dict_new(buf, len, &dict) */
size_t n;
int rc = its_zstd_decompress(ctx, dst, cap, src, src_len, dict, &n);
```

Files: `its_zstd.h` (API), `its_zstd_frame.c` (frames, blocks, dictionaries), `its_zstd_entropy.c` (FSE and
Huffman tables), `its_zstd_literals.c`, `its_zstd_seq.c` (sequences, repeat offsets, execution),
`its_xxh64.c` (checksum).

## Tests

```
make -C ingot its-test     # round trip against the zstd CLI (needs zstd) + must-fail suite
make -C ingot its-asan     # must-fail suite under ASan + UBSan (after its-test)
sh ingot/tests/fuzz_its_zstd.sh 1800 4        # libFuzzer, 4 jobs x 30 min (LLVM clang)
sh ingot/tests/diff_its_zstd.sh               # fuzz corpus decoded by both us and the zstd CLI: same outcome
sh ingot/tests/its_zstd_mutants.sh            # every decoder mutant must fail a test
```

- Round trip (`tests/test_its_zstd.sh`): text, code, a binary, random, zeros, small-delta integers, runs,
  3-byte tokens (blocks of more than 32,512 sequences), empty and tiny inputs; levels 1, 3, 19, 22 and
  `--fast`; no checksum; unknown content size; long mode (windows 2^27 and 2^31) on a file with matches 48 MB
  apart; multi-threaded frames; concatenated and skippable frames; trained dictionaries (with and without the
  ID in the frame) and a raw-content dictionary. Output must be byte-identical.
- Must-fail (`tests/test_its_zstd.c`): hand-made frames for each error the format names (including Huffman and
  sequence streams with unread bits, and dictionary repeat offsets past the content); every truncation of
  a set of frames fails; every bit flip of a checksummed frame fails or decodes to the original; a buffer one
  byte short fails; a small window limit refuses large windows; random block bodies never crash.
