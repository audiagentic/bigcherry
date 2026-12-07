#include "format/radfile.h"
#include <cstdio>
using namespace rad;
int main(int c,char**v){ RadFile f; if(f.open(v[1])!=0) return 1;
 for(int64_t i=0;i<f.meta_count();++i){ const RadFileKV& kv=f.meta_at(i);
  if(kv.type==RAD_P_STR) printf("S\t%s\t%s\n", f.str(kv.key), f.str(kv.v.s));
  else if(kv.type==RAD_P_INT) printf("I\t%s\t%lld\n", f.str(kv.key), (long long)kv.v.i);
  else printf("F\t%s\t%.17g\n", f.str(kv.key), kv.v.f);} }
