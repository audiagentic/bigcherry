# gfx1100 MXFP4 scale handling

The NCK03 experiment covers both token-order and sorted activations. The weight group
is always 32. Each 128-wide tile consumes four activation scales when a_group is 32
and one otherwise. E8M0 code zero represents 2^-127.

Run tools/tests/patch/test_nck03_mxfp4_scales.py against the pinned RADIANCE_SRC.
Before promotion compare both projections with libref on device, including padded
and partial runs, at groups 32 and 128. No production patch set selects this package.
