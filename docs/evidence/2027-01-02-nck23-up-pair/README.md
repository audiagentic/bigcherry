# NemoChonk: pairing rows in the XTX up projection is slower (NCK23 step 3)

2 January 2027, one Radeon RX 7900 XTX. Tried: `dot_decode_wide` sharing each expert's weights between two adjacent
sorted rows, as the paired down projection already does ([kernel.diff](kernel.diff)). Result: **rejected**. No engine
source changes.

The `nck24_gate` lab cell ran the recorded route lists, the generated lists and the stress list against the current
library and one with the paired kernel in place of the wide one, with both table forms. All 318 lists of each form
gave the same live bytes and scales. Times are medians of cold launches; [summary](summary.txt), full output:
[pointer](pointer.txt), [strided](strided.txt).

| Local rows | Wide, us | Paired, us | Change |
|---|---:|---:|---:|
| 40 to 56 | 58 | 86 | +49 % |
| 56 to 72 | 73 | 103 | +42 % |
| 96 to 128 | 120 | 173 | +44 % |

(Pointer tables; strided agree within a point. Below 40 local rows neither kernel runs.)

- Reading an expert's weights once for two rows saves nothing that shows here: each row's arithmetic is unchanged,
  half as many blocks do it, and the paired kernel needs 198 vector registers, which limits the waves per SIMD.
- So at these sizes the wide kernel's time is not set by weight reads. A faster up projection needs less arithmetic
  or more outputs for each decoded input, not shared weights across rows.
- The library was rebuilt from one unit of a current build with the launch changed by hand to the paired kernel.
