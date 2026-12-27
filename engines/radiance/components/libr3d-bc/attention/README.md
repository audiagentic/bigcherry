# XTX attention

This family owns the attention tables, geometry and window wrappers, packed readers and native H128 INT8 kernels.
The parent supplies the shared packed generator directory and links the family inputs in the original order.

The two attn_h128_i8 HIP sources stay in the component root. RadAddPlugin.cmake hashes the path from that root
into the HIP compilation unit ID (-cuid). Moving either source changes that ID even when its contents stay identical.
