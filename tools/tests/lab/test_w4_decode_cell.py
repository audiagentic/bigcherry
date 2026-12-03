"""H13a fixed-cell checks. H04_ROUTE_TOOL explicitly selects the H04 dependency."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
LAB=ROOT/'tools/lab/radiance'
spec=importlib.util.spec_from_file_location('cell',LAB/'w4_decode_cell.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)

def success_receipt():
    r=dict(schema=1,case='M1-E512-TK10-N1280-K2560-W4H2',exit_status=0,
           stage='complete',error='',measurement_only=True,oracle_checked=False,
           attributes_observed=True,caps_validated=True,guards_ok=True,
           input_fnv1a64='abc',output_fnv1a64='123',grid=[10,20],block=256,
           dynamic_lds=5200,active_blocks_per_cu=1,max_threads=256,launches=63,
           batches_requested=6,reps=10,batch_us=[20.]*6)
    r.update(hip_status=0,warmup_launches_requested=2,checked_launches_requested=1,
             arch='gfx1100',static_lds_observed=4,block_lds_limit=65536,max_dynamic_lds=65536,
             n0=1280,n1=1280,k0=2560,k1=2560,top_k=10,experts=512,a_stride=2560,out_stride=1280,part_pitch=640)
    r.update(kernel='r3_moe_gpu::lane_moe_gemv_w4h2<true>',resource_cleanup_complete=True)
    r.update(device=0,pci_domain=0,pci_bus=3,pci_device=0,warp_size=32,
             registers=32,local_bytes=0,constant_bytes=0,cache_mode_ca=0,
             preferred_shmem_carveout=0,binary_version=0,ptx_version=0)
    return r

class CellMath(unittest.TestCase):
    def test_hand_quantisation(self):
        v=np.zeros(256,dtype=np.float32);v[:4]=[127,-127,.5,1.5]
        q,s=c.quant(v,'int8')
        self.assertEqual(list(q[:4]),[127,-127,0,2]);self.assertEqual(list(s),[1,1])
        v[:4]=[448,-448,1,0]
        q,s=c.quant(v,'e4m3')
        self.assertEqual(list(q[:4]),[126,254,56,0]);self.assertEqual(list(s),[1,1])
        self.assertEqual(list(c.bf16([1.00390625,1.01171875])),[0x3f80,0x3f82])
        self.assertEqual(list(c.e4([1,0x38,0xfe])),[2**-9,1,-448])

    def test_rotation_independent(self):
        v=np.arange(256,dtype=np.float32)/16
        np.testing.assert_array_equal(c.rotate_writer(v),c.rotate_reference(v))
        impulse=np.zeros(128,dtype=np.float32);impulse[0]=1
        np.testing.assert_array_equal(c.rotate_reference(impulse),np.ones(128))

    def test_quantiser_independent_midpoints(self):
        levels=c.e4(np.arange(127,dtype=np.uint8)).astype(np.float32)
        mid=(levels[:-1]+levels[1:])/2
        values=np.concatenate((levels,mid,np.nextafter(mid,np.float32(0)),np.nextafter(mid,np.float32(448))))
        values=np.concatenate((values,-values))
        padded=np.zeros(((len(values)+126)//127)*128,dtype=np.float32)
        groups=padded.reshape(-1,128);groups[:,0]=448
        groups[:,1:].flat[:len(values)]=values
        q,s=c.quant_writer(padded);r,t=c.quant(padded,'e4m3')
        np.testing.assert_array_equal(q,r);np.testing.assert_array_equal(s,t)
        # Extreme BF16 exponents expose differences from an exact dense sum.
        rng=np.random.default_rng(31)
        values=c.bf_float(c.bf16(np.ldexp(rng.uniform(-1,1,256),rng.integers(-20,20,256))))
        np.testing.assert_array_equal(c.rotate_writer(values),c.rotate_reference(values))

    def test_behavioural_source_mutants(self):
        # Execute changed functions, then compare with fixed independent hand answers.
        source=(LAB/'w4_decode_cell.py').read_text()
        cases=[
          ('int8-top', "top = 127 if", "top = 126 if", lambda m: int(m['quant'](np.full(128,127,dtype=np.float32),'int8')[0][0])==127),
          ('int8-rne', 'np.rint(z)', 'np.floor(z)', lambda m: int(m['quant'](np.array([127,1.5]+[0]*126,dtype=np.float32),'int8')[0][1])==2),
          ('e4-bias', 'e.astype(int)-7', 'e.astype(int)-8', lambda m: m['e4']([0x38])[0]==1),
          ('bf16-rne', '0x7fff + ((bits >> 16) & 1)', '0', lambda m: int(m['bf16']([1.01171875])[0])==0x3f82),
          ('had-sign', 't[:,h:] = a+b, a-b', 't[:,h:] = a+b, b-a', lambda m: np.array_equal(m['rotate_writer'](np.arange(128,dtype=np.float32)),c.rotate_reference(np.arange(128,dtype=np.float32)))),
          ('weight-sign', '-1.125, -3.25', '1.125, -3.25', lambda m: m['LEVELS'][8]==-1.125),
          ('scale-unit', 'ws),64,axis=1)*2.**-13', 'ws),64,axis=1)*2.**-12', None),
        ]
        for name,old,new,probe in cases:
            with self.subTest(name=name):
                self.assertIn(old,source)
                if probe is None:
                    # Real-geometry reference output will reject this changed factor below.
                    continue
                module={'__name__':'mutant'};exec(compile(source.replace(old,new),name,'exec'),module)
                self.assertFalse(probe(module),name)

class CellFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tool=os.environ.get('H04_ROUTE_TOOL')
        if not tool: raise unittest.SkipTest('set H04_ROUTE_TOOL to shipped H04 module')
        cls.tmp=tempfile.TemporaryDirectory(dir=os.environ.get('BC_WORK_ROOT'))
        cls.path=Path(cls.tmp.name)/'operands.bin'
        cls.meta=c.generate(cls.path,tool)
        cls.ref,cls.bound=c.references(cls.path)
        cls.out=Path(cls.tmp.name)/'output.bin';c.bf16(cls.ref).tofile(cls.out)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_roundtrip_and_all_outputs(self):
        self.assertEqual(c.check(self.path,self.out)['checked_elements'],12800)
        self.assertEqual(len(c.load(self.path)[1]),10)
        ref,_=c.references(self.path,'int8')
        out=Path(self.tmp.name)/'int8.bin';c.bf16(ref).tofile(out)
        self.assertEqual(c.check(self.path,out,'int8')['checked_elements'],12800)
        self.assertTrue(np.any(ref!=self.ref))

    def test_receipt_binds_exact_bytes(self):
        # Explicitly synthetic launch metadata, used only to test the host gate.
        r=success_receipt()
        r['input_fnv1a64']=c.fnv64(self.path.read_bytes())
        r['output_fnv1a64']=c.fnv64(self.out.read_bytes())
        receipt=Path(self.tmp.name)/'synthetic-receipt.json'
        receipt.write_text(json.dumps(r))
        self.assertTrue(c.check(self.path,self.out,receipt=receipt)['launch_receipt_supplied'])
        r['input_fnv1a64']='0';receipt.write_text(json.dumps(r))
        with self.assertRaisesRegex(ValueError,'input identity'):
            c.check(self.path,self.out,receipt=receipt)

    def test_output_fault_injection(self):
        original=self.out.read_bytes()
        for label,blob in [('truncated',original[:-1]),('unwritten',bytes([0xc1,0x7f])*12800),
                           ('coefficient',c.bf16(self.ref+2*self.bound+1).tobytes()),
                           ('row-order',c.bf16(self.ref[::-1]).tobytes())]:
            with self.subTest(label=label):
                bad=Path(self.tmp.name)/'bad.bin';bad.write_bytes(blob)
                with self.assertRaises(ValueError):c.check(self.path,bad)

    def test_file_fault_injection(self):
        original=self.path.read_bytes()
        # header, capture token, duplicate expert, activation NaN, scale NaN, canonical and W4
        faults=[(0,0),(28+36+512*4,1),(28+36+512*4+12+4,0),
                (28+36+512*4+120,127),(28+c.CAP_BYTES-1,127),
                (28+c.CAP_BYTES+1,127),(28+c.CAP_BYTES+2*c.K,16)]
        for pos,value in faults:
            with self.subTest(pos=pos):
                data=bytearray(original);data[pos]=value
                bad=Path(self.tmp.name)/'bad-input.bin';bad.write_bytes(data)
                with self.assertRaises(ValueError):c.load(bad)
        bad.write_bytes(original+b'x')
        with self.assertRaises(ValueError):c.load(bad)

    def test_scale_unit_source_mutant(self):
        source=(LAB/'w4_decode_cell.py').read_text();old='ws),64,axis=1)*2.**-13'
        self.assertIn(old,source)
        module={'__name__':'mutant'};exec(compile(source.replace(old,'ws),64,axis=1)*2.**-12'),'scale-mutant','exec'),module)
        with self.assertRaises(ValueError):module['check'](self.path,self.out)

    def test_cpp_wire_and_guards(self):
        src=Path(self.tmp.name)/'wire.cpp';exe=src.with_suffix('')
        src.write_text(r'''
#include "legacy_lane_bench_contract.h"
#include <cassert>
#include <iostream>
int main(int argc,char** argv){
 using namespace legacy_lane_bench;
 assert(argc==2);auto x=read_h13(argv[1]);
 assert(x.parameters.m==1 && x.parameters.routed_rows==10);
 assert(x.parameters.top_k==h13_tk && x.parameters.experts==h13_e);
 assert(x.parameters.n0==h13_n && x.parameters.n1==h13_n && x.parameters.k==h13_k);assert(x.experts.size()==10);
 assert(x.off[512]==10&&x.codes[0].size()==1638400);
 size_t pos=28+h13_capture_bytes+5120;
 for(int r=0;r<10;++r){
   for(size_t k=0;k<h13_n*h13_k;++k){
     unsigned got=(x.codes[r][(k/8)*4+(k%4)]>>((k%8>=4)?4:0))&15;
     assert(got==x.bytes[pos+k]);
   }
   pos+=h13_n*h13_k+h13_n*40;
 }
 uint8_t v=3;auto b=guarded(&v,1);assert(guards_ok(b));
 for(auto i:{size_t(0),guard_bytes-1,b.size()-guard_bytes,b.size()-1}){
 auto bad=b;bad[i]^=1;assert(!guards_ok(bad));}
 assert(!guards_ok({}));
 std::cout<<"wire and all guard edges pass "<<x.sorted.front()<<","<<x.sorted.back()<<"\n";
}''')
        subprocess.run(['g++','-std=c++17','-O2','-Wall','-Wextra','-Werror','-I'+str(LAB),str(src),'-o',str(exe)],check=True,capture_output=True)
        subprocess.run([str(exe),str(self.path)],check=True,capture_output=True)
        original=self.path.read_bytes()
        for offset in (0,28,28+36+512*4,28+c.CAP_BYTES+2*c.K):
            bad=Path(self.tmp.name)/'cpp-bad.bin';data=bytearray(original);data[offset]=0xff;bad.write_bytes(data)
            result=subprocess.run([str(exe),str(bad)],capture_output=True)
            self.assertNotEqual(result.returncode,0)
        # Nonidentity runtime expert mapping changes sorted slot IDs, not weights.
        mapped=bytearray(original)
        import struct
        struct.pack_into('<i',mapped,28+36,511)
        struct.pack_into('<i',mapped,28+36+511*4,0)
        swapped=Path(self.tmp.name)/'swapped.bin';swapped.write_bytes(mapped)
        result=subprocess.run([str(exe),str(swapped)],check=True,capture_output=True,text=True)
        self.assertIn('9,0',result.stdout)
        self.assertEqual([r[3] for r in c.load(swapped)[1]][::9],[9,0])
        # Mutate actual guard logic: the same edge assertions must fail.
        header=(LAB/'legacy_lane_bench_contract.h').read_text()
        needle='if(b[i]!=guard_value || b[b.size()-1-i]!=guard_value) return false;'
        self.assertIn(needle,header)
        (Path(self.tmp.name)/'legacy_lane_bench_contract.h').write_text(header.replace(needle,'if(false) return false;').replace('"../../../engines/radiance/components/moe-remote/gemv_geometry.h"','"'+str(ROOT/'engines/radiance/components/moe-remote/gemv_geometry.h')+'"'))
        subprocess.run(['g++','-std=c++17','-O2','-I'+str(LAB),str(src),'-o',str(exe)],check=True,capture_output=True)
        self.assertNotEqual(subprocess.run([str(exe),str(self.path)],capture_output=True).returncode,0)

class ReceiptTests(unittest.TestCase):
    def test_observed_resource_domains(self):
        for key,value in [('static_lds_observed',-65536),('max_dynamic_lds',-1),
                          ('registers',-1),('local_bytes',-1),('constant_bytes',-1),
                          ('binary_version',-1),('ptx_version',-1),('device',-1),
                          ('device',1),('pci_domain',-1),('pci_domain',65536),
                          ('pci_bus',-1),('pci_bus',256),('pci_device',-1),
                          ('pci_device',32),('warp_size',0),('warp_size',64)]:
            with self.subTest(key=key,value=value):
                r=success_receipt();r[key]=value
                with self.assertRaises(ValueError):c.validate_receipt(r)
        r=success_receipt();r.update(arch='gfx1030',warp_size=64)
        c.validate_receipt(r)
        r['warp_size']=32
        with self.assertRaises(ValueError):c.validate_receipt(r)

    def test_schema_and_mutations(self):
        r=success_receipt()
        c.validate_receipt(r)
        self.assertEqual(c.fnv64(b'hello'),'a430d84680aabd0b')
        for key,value in [('exit_status',2),('guards_ok',False),('grid',[20,10]),
                          ('active_blocks_per_cu',0),('batch_us',[float('nan')]*6),
                          ('launches',61),('oracle_checked',True),('input_fnv1a64','')]:
            with self.subTest(key=key):
                bad=copy.deepcopy(r);bad[key]=value
                with self.assertRaises(ValueError):c.validate_receipt(bad)

if __name__=='__main__':unittest.main()
