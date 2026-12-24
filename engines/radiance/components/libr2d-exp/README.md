# Experimental RX 6900 XT kernels

The build stages this plugin in `experimental_home/kernels`. Release packaging excludes it.
Use it only in a test home ahead of `libr2d-bc` in the helper's list. No production layout depends on it.

The four rows serve NemoChonk's expert format (MXFP4 weights, group-32 E4M3 activations) on a gfx1030
remote-MoE helper. They work, but the helper was slower than running those experts on the engine cards.

The shipped `archs.yaml` does not list `mxfp4_up` for gfx1030, because no shipped library serves it there.
An experiment adds `mxfp4_up` to the `formats` of its test home's copy.

List each row in `rows.toml` with its active plan or a reason to hold it. When promoting a row, move its
source to `libr2d-bc`, restore the format in `archs.yaml` and remove its entry here.
