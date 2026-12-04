# ingotts — IngotTS text shards

IngotTS ("text shards") is the Ingot format for training data and logs: documents packed into blocks, each block
one Zstandard frame, so a reader decodes only the block it needs. This directory holds the shard container
(`ingotts.h`), the block encoder and our Zstandard decoder (`its_zstd.h`).

IngotTS uses the Zstandard format ([RFC 8878](https://www.rfc-editor.org/rfc/rfc8878)) with our own encoder
and decoder, written from the RFC. No code from the reference implementation is used, linked or vendored; the
`zstd` command-line tool appears only in tests, as an independent decoder to check our frames against.

## Shards (v2, `ingotts.h`)

```
sealed: header (80 B) | frame 0 ... frame N-1 | index (24 B per block) | footer (96 B)
open:   header (80 B) | frame 0 ... frame k-1
```

- Header and footer carry magic, major and minor version, flags (separator, checksums, dictionary), the
  dictionary's kind, zstd ID and sha256, and an XXH64-based check; the footer adds the index offset, block and
  document counts, decoded bytes and the index's XXH64. Readers refuse an unknown major version and ignore
  unknown minor flags. v1 shards (16 B header, 32 B footer) are read by the same calls.
- Each block is one frame: single segment (window = the block), content size and checksum always present, no
  history across blocks. A block decodes alone (`its_block_decode`), from a sealed shard's index or from an
  open shard by (offset, size).
- Open shards grow by appending frames (`its_shard_create`, `its_shard_append`/`its_shard_add`, optional
  fdatasync per append). `its_shard_seal` appends the index and footer; nothing before the end is rewritten.
  After a crash, `its_shard_reopen` decodes every frame and truncates at the first torn or failing one.
- Dictionaries are named by the sha256 of the file: formatted (kind 1, with its zstd ID) or raw content (kind
  2, up to 8 MiB).
- Encoder: level 0 writes raw blocks (valid frames, ratio about 1.0). Levels 1 (fast) and 2 (high) are not
  built yet.

```c
its_enc *e = its_enc_new(ITS_LEVEL_RAW, 4 << 20);
its_wshard *w;
its_shard_create("a.its", 0, NULL, 4 << 20, &w);         /* separator byte 0 */
its_shard_add(w, e, block, len, ITS_LEVEL_RAW, ITS_SYNC_DATA, &offset, &csize);
its_shard_seal(w);

its_shard *s;
its_shard_open("a.its", NULL, 0, &s, err, sizeof(err));
its_shard_decode(s, dctx, i, dst, cap);                     /* any block, any thread, own dctx */
```

## Decoder (`its_zstd.h`)

The decoder covers the whole frame format: frame and block headers; raw, RLE and compressed blocks; Huffman
literals (1 or 4 streams, treeless reuse); FSE sequences (predefined, RLE, described and repeat tables); repeat offsets;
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
Container: `ingotts.h` (API), `its_container_internal.h`, `its_container_format.c` (layouts, frame rules),
`its_dict.c`, `its_enc.c`, `its_block.c` (block decode, crash-recovery walk), `its_shard_read.c`,
`its_shard_write.c`, `its_sha256.c` (FIPS 180-4, so this directory depends on nothing else).

## Tests

```
make -C ingot its-test     # round trip against the zstd CLI (needs zstd) + must-fail suite
make -C ingot its-asan     # must-fail suite under ASan + UBSan (after its-test)
sh ingot/tests/fuzz_its_zstd.sh 1800 4        # libFuzzer, 4 jobs x 30 min (LLVM clang)
sh ingot/tests/diff_its_zstd.sh               # fuzz corpus decoded by both us and the zstd CLI: same outcome
sh ingot/tests/its_zstd_mutants.sh            # every decoder mutant must fail a test
make -C ingot its its2-test  # v2: C suites, kill -9 crash test, 8-thread test, zstd CLI oracle, golden hashes
make -C ingot its2-asan      # v2 suites under ASan + UBSan
make -C ingot its2-tsan      # 8 threads decoding one shard under TSan
sh ingot/tests/fuzz_its_shard.sh 1800 4    # v2 container libFuzzer, 4 jobs x 30 min
sh ingot/tests/its_container_mutants.sh       # every container mutant must fail a test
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
- v2 (`tests/test_its_container.c`, `test_its_shard_rw.c`, `test_its_crash.c`, `test_its_threads.c`,
  `test_its_container.sh`): sha256 vectors; level-0 frames at every size edge decode in ours and in the CLI,
  with no dictionary, raw dictionaries of 1, 4 and 8 MiB and a formatted one; each v2 frame rule and dictionary
  error; golden v1 and v2 shards (`tests/data/`, made by `make_its_golden.sh`) decode and rewrite
  byte-identical; a major-3 shard is refused; every single-bit flip of header, index and footer and every
  truncation is caught; open shards survive kill -9 during appends and every truncation point, keeping every
  block whose append returned; the sha256 of every level-0 output matches `tests/data/its_v2_golden.sha256`.
