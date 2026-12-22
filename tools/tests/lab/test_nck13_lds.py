import pytest
from lab.radiance.nck13_lds import SYMBOL, audit


def test_back_edge():
    loop = f"""00000000 <{SYMBOL}>:
    s_waitcnt lgkmcnt(0) // 00000000: BF89FC07
    s_barrier // 00000004: BFBD0000
    ds_store_b32 v2, v12 // 00000008: D8340000 00000C02
    s_cbranch_scc0 65532 // 00000010: BFA1FFFC
    s_endpgm // 00000014: BFB00000
    """
    assert audit(loop) == [4]
    assert not audit(loop.replace("BFA1FFFC", "BFA1FFFB"))
    with pytest.raises(ValueError, match="missing target"):
        audit(loop.replace("BFA1FFFC", "BFA1FFFA"))
    with pytest.raises(ValueError, match="symbol"):
        audit("")


def test_built_gfx1100_loop():
    """Run on a built gfx1100 code object without opening any GPU."""
    import os
    import subprocess

    code = os.getenv("NCK13_GFX1100_CODE_OBJECT")
    if not code:
        pytest.skip("set NCK13_GFX1100_CODE_OBJECT to the gfx1100 i8a8 image")
    objdump = os.getenv("LLVM_OBJDUMP", "llvm-objdump")
    asm = subprocess.check_output(
        [objdump, "-d", "--disassemble-symbols=" + SYMBOL, code], text=True
    )
    assert audit(asm) == []
