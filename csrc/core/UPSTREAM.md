# csrc/core

A copy of `SIRAT-release/src` without the R entry points (`R_exports.c`, `init.c`), changed only
to drop the R API:

- `R_Calloc`, `R_Realloc` and `R_Free` became `calloc`, `realloc` and `free`. Allocations are
  checked, and a failure returns an "out of memory" error.
- `R_NegInf` became `-INFINITY`. `dgamma` comes from `rmathlib.h`.

The upstream files it was copied from (`sha256sum`). `data-raw/check-core-upstream.sh` lists the
ones that have changed since.

```
14410cd9226d603c76a3af3974bba4653c056edbd9ccc59241f7b6353cb44534  abundance.c
ca9a828efe8037afec69618b658260bb6273c616908dde8a49f8e4b582a2861d  atac.c
d1dfa51a83a1580867e62897499a9989aede00667702e5b2223036a6fd3b1c8a  bucket.c
19aec0f1499aa4c8dbbc8776b519051c6f53c03d091517413373a4d1170299ba  cells.c
a8f66a13e2ecfaafeadc2a63a450c3c3366d9bfc84ff610c925de565ff8fced0  engine.c
43e55e3017d6f233fcfd810510a8b1fbe0943518a25434858cf1167e4ac7251b  fasta.c
a0d177f94904a486de4b82837e26afe1848ed5aa96122cac9a04e5c3490dff06  fastq.c
e661e06bbf5a017880da621c9973195f6e1a275a34ea354a2e45af3b09faa585  fragment.c
54af29aa1edfbef04b8f77a42da539ad7dccfbd4cbc1c559868d90736e8a8acd  library.c
c17490d6d329cd4754f1d6ce6823bb7384766afc30dc495a4fd721d9dc2a7f1a  molecules.c
54179a932d9414c55a1a227ea2cb39d8245242e0ba0a549a621d003b637e103f  pcr.c
485f3bb44324d62a452e9cf82ee97149296725f2d693138f10049b9ac12e9b96  rdist.c
bbd8407294f8fa084a2890dbac7d6aa3ea46ae0d734dd46c4b6852159808bf72  reads.c
002583c3851059d0ebdefc58c4082fdd0f059af5a7a99ebd5f34fdffd9f6dc5e  sequencer.c
34e492794b72827e8ed7ddb23dc0005b0a4311bd9af1d98178335a2cb0f0cf13  SIRAT.h
3a5da1839d6b2188362e5f212bd0f3600c2ae6a4b3ae443d3841aff81a666002  util.c
a1dc2398c896651ef3bcf84a95d6c8ad0f6e727fed578dd043cdcfdf22212b5f  xoshiro.c
```
