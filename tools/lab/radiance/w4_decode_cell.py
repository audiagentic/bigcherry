#!/usr/bin/env python3
"""H13a host-only one-cell operand writer and independent output oracle. Requires NumPy.
See legacy_lane_h13a.md for wire layout, source rules and unverified boundaries.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct
import numpy as np

N, K, E, TK = 1280, 2560, 512, 10
CAP_BYTES = 36 + E*4 + TK*12 + K + K//128*4
FILE_BYTES = 28 + CAP_BYTES + K*2 + TK*(N*K + N*K//64)
LEVELS = np.array([1.125, 3.25, 5.5, 8, 11, 14, 18, 22,
                   -1.125, -3.25, -5.5, -8, -11, -14, -18, -22])
HEADER = struct.pack('<7I', 0x41333148, 1, N, K, E, TK, CAP_BYTES)

def require(ok, why):
    if not ok:
        raise ValueError(why)

def e4(code):
    c = np.asarray(code, dtype=np.uint8)
    e, m = (c >> 3) & 15, c & 7
    return np.where(c & 128, -1., 1.) * np.where(e == 0, m * 2.**-9,
                                                      (1+m/8.) * np.exp2(e.astype(int)-7))

def bf16(values):
    bits = np.asarray(values, dtype='<f4').view('<u4')
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype('<u2')

def bf_float(bits):
    return (np.asarray(bits, dtype='<u2').astype('<u4') << 16).view('<f4')

def rotate_writer(values):
    v = np.array(values, dtype=np.float32).reshape(-1,128)
    for h in (1,2,4,8,16,32,64):
        t = v.reshape(-1,2*h)
        a, b = t[:,:h].copy(), t[:,h:].copy()
        t[:,:h], t[:,h:] = a+b, a-b
    return v.reshape(-1)

def rotate_reference(values):
    # Recursive Sylvester definition with a rounding at each butterfly level.
    # Unlike an exact dense dot, this preserves production FP32 stage rounding.
    def sylvester(v):
        if v.shape[-1] == 1:
            return v
        h=v.shape[-1]//2
        a,b=sylvester(v[...,:h]),sylvester(v[...,h:])
        return np.concatenate((a+b,a-b),axis=-1).astype(np.float32)
    return sylvester(np.asarray(values,dtype=np.float32).reshape(-1,128)).reshape(-1)

def quant_writer(values):
    # Writer uses scalar IEEE bit rounding, independent of reference enumeration.
    v=np.asarray(values,dtype=np.float32).reshape(-1,128)
    mx=np.max(np.abs(v),axis=1)
    scales=np.where(mx>0,mx*np.float32(1/448),np.float32(1)).astype('<f4')
    z=np.clip(v*(np.float32(1)/scales[:,None]),-448,448).astype('<f4')
    def encode(bits):
        bits=int(bits);sign=(bits>>24)&128;mag=bits&0x7fffffff
        if mag>=0x43e00000: return sign|126
        exponent=(mag>>23)-127;mantissa=mag&0x7fffff
        if exponent < -10: return sign
        if exponent < -6:
            shift=-6-exponent+20;mantissa|=0x800000
            q,remainder=divmod(mantissa,1<<shift);half=1<<(shift-1)
            return sign|(q+int(remainder>half or (remainder==half and q&1)))
        q,remainder=divmod(mantissa,1<<20)
        q+=int(remainder>0x80000 or (remainder==0x80000 and q&1))
        exp=exponent+7
        if q==8: q=0;exp+=1
        return sign|min((exp<<3)|q,126)
    q=np.array([encode(x) for x in z.view('<u4').flat],dtype=np.uint8)
    return q,scales

def quant(values, kind):
    v = np.asarray(values,dtype=np.float32).reshape(-1,128)
    top = 127 if kind == 'int8' else 448
    mx = np.max(np.abs(v),axis=1)
    scale = np.where(mx>0, mx*np.float32(1/top), np.float32(1)).astype('<f4')
    require(np.all(np.isfinite(scale) & (scale>0)), 'quant scale')
    z = np.clip(v*(np.float32(1)/scale[:,None]),-top,top)
    if kind == 'int8':
        q = np.rint(z).astype(np.int8)
    else:
        # Exhaustive nearest finite E4M3; even encoding wins a midpoint.
        codes = np.arange(127,dtype=np.uint8)
        levels = e4(codes)
        zabs = np.abs(z)
        hi = np.minimum(np.searchsorted(levels,zabs),126)
        lo = np.maximum(hi-1,0)
        dl, dh = zabs-levels[lo], levels[hi]-zabs
        pick_hi = (dh<dl) | ((dh==dl) & ((hi&1)==0))
        q = np.where(pick_hi,hi,lo).astype(np.uint8) | np.where(np.signbit(z),128,0).astype(np.uint8)
    return q.reshape(-1), scale

def h04_module(path):
    spec = importlib.util.spec_from_file_location('h13_h04',path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def generate(output, route_tool, seed=17):
    rng = np.random.default_rng(seed)
    canonical = bf16(rng.integers(-128,129,K).astype(np.float32)/16)
    q, s = quant_writer(rotate_writer(bf_float(canonical)))
    h04 = h04_module(route_tool)
    experts = [0,1,4,17,32,63,128,255,510,511]
    routes = [(0,e,0x3f80,slot) for slot,e in enumerate(experts)]
    cap = struct.pack('<9I',h04.CAPTURE_MAGIC,3,0,1,TK,K,E,TK,128)
    cap += struct.pack('<512i',*range(E))
    cap += b''.join(struct.pack('<iiHH',*r) for r in routes) + q.tobytes() + s.tobytes()
    # H04's shipped decoder/semantic validator is the route authority.
    import tempfile
    with tempfile.NamedTemporaryFile(dir=Path(output).parent, suffix='.capture') as tmp:
        tmp.write(cap); tmp.flush()
        decoded = h04.decode_capture(tmp.name)
        require(not h04.validate_capture(decoded),'H04 generated capture')
    with Path(output).open('wb') as f:
        f.write(HEADER+cap+canonical.tobytes())
        for _ in experts:
            f.write(rng.integers(0,16,(N,K),dtype=np.uint8).tobytes())
            f.write(rng.choice(np.array([0x28,0x30,0x38,0x40,0x48],dtype=np.uint8),(N,K//64)).tobytes())
    return {'schema':1,'origin':'synthetic model geometry; not real traffic or model weights',
            'seed':seed,'operand_sha256':hashlib.sha256(Path(output).read_bytes()).hexdigest(),
            'h04_sha256':hashlib.sha256(Path(route_tool).read_bytes()).hexdigest()}

def load(path):
    require(Path(path).stat().st_size == FILE_BYTES,'operand length')
    data = Path(path).read_bytes()
    require(data[:28] == HEADER,'operand header')
    cap = data[28:28+CAP_BYTES]
    h = struct.unpack_from('<9I',cap)
    require(h[:2]==(0x52335243,3) and h[2]<128 and h[3:]==(1,TK,K,E,TK,128),'capture header')
    slots = np.frombuffer(cap,dtype='<i4',count=E,offset=36)
    require(np.all((slots>=-1)&(slots<E)),'slot map')
    routes = [struct.unpack_from('<iiHH',cap,36+E*4+i*12) for i in range(TK)]
    require(all(t==0 and 0<=e<E and 0<=s<TK and (w&0x7f80)!=0x7f80 for t,e,w,s in routes),'route range')
    require(all(slots[r[1]]>=0 for r in routes),'route absent expert')
    routes=[(t,int(slots[e]),w,s) for t,e,w,s in routes]
    require(len({r[1] for r in routes})==TK and len({r[3] for r in routes})==TK,'duplicate route')
    aq = np.frombuffer(cap,dtype=np.uint8,count=K,offset=36+E*4+TK*12)
    scales = np.frombuffer(cap,dtype='<f4',count=K//128,offset=len(cap)-80)
    require(not np.any((aq==127)|(aq==255)),'activation code')
    require(np.all(np.isfinite(scales)&(scales>0)),'activation scale')
    canonical = np.frombuffer(data,dtype='<u2',count=K,offset=28+CAP_BYTES)
    require(np.all(np.isfinite(bf_float(canonical))),'canonical finite')
    wantq,wants = quant(rotate_reference(bf_float(canonical)),'e4m3')
    require(np.array_equal(wantq,aq) and np.array_equal(wants,scales),'canonical quantisation mismatch')
    weights=[];pos=28+CAP_BYTES+2*K
    for _ in range(TK):
        codes=np.frombuffer(data,dtype=np.uint8,count=N*K,offset=pos).reshape(N,K);pos+=N*K
        ws=np.frombuffer(data,dtype=np.uint8,count=N*K//64,offset=pos).reshape(N,K//64);pos+=N*K//64
        require(np.all(codes<16),'weight code')
        require(not np.any((ws==127)|(ws==255)),'weight scale code')
        weights.append((codes,ws))
    return data, sorted(routes,key=lambda r:r[1]), canonical, aq, scales, weights

def references(path, kind='e4m3'):
    data,routes,bits,aq,scales,weights=load(path)
    if kind=='int8':
        aq,scales=quant(rotate_reference(bf_float(bits)),'int8')
        act=aq.astype(np.float64)
    else:
        act=e4(aq)
    act *= np.repeat(scales,128)
    refs=[];bounds=[]
    for codes,ws in weights:
        # Canonical logical matrix, no production relayout or lane reduction reused.
        w=LEVELS[codes]*np.repeat(e4(ws),64,axis=1)*2.**-13
        products=w*act
        ref=np.sum(products,axis=1,dtype=np.float64)
        l1=np.sum(np.abs(products),axis=1,dtype=np.float64)
        # Standard gamma envelope for <=2K+64 F32 operations plus BF16 RNE.
        count=2*K+64;gamma=(count*2.**-24)/(1-count*2.**-24)
        bound=gamma*l1*(1+2.**-8)+np.abs(ref)*2.**-8+2.**-133
        refs.append(ref);bounds.append(bound)
    return np.array(refs),np.array(bounds)

def fnv64(data):
    value=14695981039346656037
    for byte in data:
        value=((value ^ byte)*1099511628211) & ((1<<64)-1)
    return format(value,'x')

def check(path, output, kind='e4m3', receipt=None):
    require(Path(output).stat().st_size==TK*N*2,'output length')
    got=bf_float(np.fromfile(output,dtype='<u2')).reshape(TK,N).astype(np.float64)
    if receipt is not None:
        r=validate_receipt(json.loads(Path(receipt).read_text()))
        require(r['input_fnv1a64']==fnv64(Path(path).read_bytes()),'receipt input identity')
        require(r['output_fnv1a64']==fnv64(Path(output).read_bytes()),'receipt output identity')
        require(kind=='e4m3','legacy receipt reference')
    ref,bound=references(path,kind)
    good=np.isfinite(got)&(np.abs(got-ref)<=bound)
    require(np.all(good),f'oracle mismatch: {np.count_nonzero(~good)} / {TK*N}')
    return {'schema':1,'reference':kind,'checked_elements':TK*N,'status':'pass',
            'device_execution_verified':False, 'launch_receipt_supplied':receipt is not None,
            'operand_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            'output_sha256':hashlib.sha256(Path(output).read_bytes()).hexdigest()}

def validate_receipt(r, success=True):
    integer_fields=('schema','exit_status','hip_status','device','pci_domain','pci_bus','pci_device',
                    'warp_size','block_lds_limit','block','dynamic_lds','n0','n1','k0','k1',
                    'top_k','experts','a_stride','out_stride','part_pitch','static_lds_observed',
                    'max_dynamic_lds','max_threads','registers','local_bytes','constant_bytes',
                    'cache_mode_ca','preferred_shmem_carveout','binary_version','ptx_version',
                    'active_blocks_per_cu','warmup_launches_requested','checked_launches_requested',
                    'launches','batches_requested','reps')
    for field in integer_fields:
        require(type(r[field]) is int,'receipt integer '+field)
    for field in ('measurement_only','oracle_checked','attributes_observed','caps_validated','guards_ok','resource_cleanup_complete'):
        require(type(r[field]) is bool,'receipt boolean '+field)
    for field in ('case','stage','error','arch','kernel'):
        require(isinstance(r[field],str),'receipt string '+field)
    require(isinstance(r['grid'],list) and len(r['grid'])==2 and all(type(v) is int for v in r['grid']),'receipt grid')
    require(isinstance(r['batch_us'],list),'receipt batches')
    require(r['kernel']=='r3_moe_gpu::lane_moe_gemv_w4h2<true>','receipt kernel')
    require(r['schema']==1 and r['case']=='M1-E512-TK10-N1280-K2560-W4H2','receipt identity')
    require(type(r['exit_status']) is int and r['measurement_only'] is True and r['oracle_checked'] is False,'receipt status')
    require(6<=r['batches_requested']<=20 and 1<=r['reps']<=100,'receipt bounds')
    for k in ('input_fnv1a64','output_fnv1a64'):
        require(isinstance(r[k],str) and 0<len(r[k])<=16 and all(c in '0123456789abcdef' for c in r[k]),'receipt hash')
    if success:
        # Observed resource sizes cannot be negative: otherwise a fabricated
        # static LDS value can bypass the total shared-memory budget check.
        for field in ('static_lds_observed','max_dynamic_lds','registers','local_bytes',
                      'constant_bytes','binary_version','ptx_version'):
            require(r[field]>=0,'receipt nonnegative '+field)
        require(r['device']==0,'receipt device')
        require(0<=r['pci_domain']<=65535 and 0<=r['pci_bus']<=255 and
                0<=r['pci_device']<=31,'receipt PCI address')
        require(r['exit_status']==0 and r['stage']=='complete' and r['error']=='','receipt failure')
        require(all(r[k] is True for k in ('attributes_observed','caps_validated','guards_ok','resource_cleanup_complete')),'receipt checks')
        require(r['grid']==[10,20] and r['block']==256 and r['dynamic_lds']==5200,'receipt launch')
        require(r['hip_status']==0 and r['warmup_launches_requested']==2 and r['checked_launches_requested']==1,'receipt HIP status')
        require(r['active_blocks_per_cu']>0 and r['max_threads']>=256,'receipt occupancy')
        require(r['arch'].split(':')[0] in ('gfx1100','gfx1030'),'receipt ISA')
        # The supported gfx1030 and gfx1100 W4H2 code objects both use wave32.
        require(r['warp_size']==32,'receipt warp size')
        require(r['static_lds_observed']+r['dynamic_lds']<=r['block_lds_limit'],'receipt LDS')
        require(r['max_dynamic_lds']<=0 or r['dynamic_lds']<=r['max_dynamic_lds'],'receipt dynamic LDS')
        require([r[k] for k in ('n0','n1','k0','k1','top_k','experts','a_stride','out_stride','part_pitch')]==[N,N,K,K,TK,E,K,N,N//2],'receipt arguments')
        require(r['launches']==3+r['batches_requested']*r['reps'],'receipt launches')
        require(len(r['batch_us'])==r['batches_requested'] and all(type(t) in (int,float) and math.isfinite(t) and t>0 for t in r['batch_us']),'receipt timing')
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    g=sub.add_parser('generate');g.add_argument('operands');g.add_argument('--route-tool',required=True);g.add_argument('--seed',type=int,default=17)
    c=sub.add_parser('check');c.add_argument('operands');c.add_argument('output');c.add_argument('--reference',choices=['e4m3','int8'],default='e4m3');c.add_argument('--receipt')
    r=sub.add_parser('receipt');r.add_argument('receipt')
    a=p.parse_args()
    try:
        if a.cmd=='generate': result=generate(a.operands,a.route_tool,a.seed)
        elif a.cmd=='check': result=check(a.operands,a.output,a.reference,a.receipt)
        else: result=validate_receipt(json.loads(Path(a.receipt).read_text()))
        print(json.dumps(result,sort_keys=True,indent=2))
    except (ValueError,OSError,KeyError,TypeError) as e:
        p.exit(2,f'{e}\n')

if __name__=='__main__':
    main()
