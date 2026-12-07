#include "format/radfile.h"
#include <cstdio>
using namespace rad;
int main(int c,char**v){ RadFile f; if(f.open(v[1])!=0) return 1;
 for(int64_t i=0;i<f.entry_count();++i){ const RadFileEntry& e=f.entry(i); uint64_t by=0;
  for(uint32_t k=0;k<e.n_planes;++k) by+=f.plane(e,k).bytes;
  printf("%s\t%d\t%d\t%llu\n", f.str(e.name), e.layer, e.expert, (unsigned long long)by);} }
