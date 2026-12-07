// kmbtrace c.kmb q end : follow logical value on qubit q backwards from op 'end' through SWAPs until it is written.
// One forward pass storing, per op touching any qubit, nothing; instead we do repeated backward-chasing using a forward index of ops for the current qubit.
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#define IDM 0x1FFFFFFFu
typedef struct{uint32_t k; uint8_t b,nq,d; uint32_t q[3]; int32_t c;} Op;
int main(int argc,char**argv){int fd=open(argv[1],O_RDONLY);struct stat st;fstat(fd,&st);const uint8_t*D=mmap(0,st.st_size,PROT_READ,MAP_SHARED,fd,0);
 uint32_t Q=atoi(argv[2]); size_t END=strtoull(argv[3],0,10); int maxsteps=argc>4?atoi(argv[4]):40;
 const uint8_t*OPS=0;size_t NOPS=0;const uint32_t*Q3[3],*Q2[2],*Q1=0,*BT=0,*CD=0;size_t pos=104;
 while(pos<(size_t)st.st_size){uint64_t pt,pl;memcpy(&pt,D+pos,8);memcpy(&pl,D+pos+8,8);pos+=16;const void*p=D+pos;
  switch(pt){case 1:OPS=p;NOPS=pl;break;case 2:Q3[0]=p;break;case 3:Q3[1]=p;break;case 4:Q3[2]=p;break;case 5:Q2[0]=p;break;case 6:Q2[1]=p;break;case 7:Q1=p;break;case 8:BT=p;break;case 9:CD=p;break;}pos+=pl;}
 // store per-qubit op lists (only ops < END) : count first
 uint32_t NQ=900; size_t *cnt=calloc(NQ,sizeof(size_t));
 for(int pass=0;pass<2;pass++){}
 // simple: store all ops with qubits into array of Op for k<END (approx 120M*24B = too big) -> store only 2- and 3-qubit+1q ops compactly per qubit lists
 size_t i3=0,i2=0,i1=0,ib=0,ic=0;int d=0;
 Op **L=calloc(NQ,sizeof(Op*)); size_t *cap=calloc(NQ,sizeof(size_t));
 for(size_t k=0;k<NOPS&&k<END;k++){uint8_t o=OPS[k];if(o==0x81){ic++;d++;continue;}uint8_t b=o&0x7F,nq=(o&0x30)>>4;if(b==0x01){d--;continue;}
  Op x;x.k=k;x.b=b;x.nq=nq;x.d=d;x.c=-1;x.q[0]=x.q[1]=x.q[2]=0;
  if(nq==3){for(int j=0;j<3;j++)x.q[j]=Q3[j][i3]&IDM;i3++;}else if(nq==2){for(int j=0;j<2;j++)x.q[j]=Q2[j][i2]&IDM;i2++;}else if(nq==1){x.q[0]=Q1[i1++]&IDM;}
  if((b>=0x40&&b<=0x42)||b==0x50)ib++;
  if(o&0x80){x.c=CD[ic++]&IDM;}
  for(int j=0;j<nq;j++){uint32_t q=x.q[j]; if(cnt[q]==cap[q]){cap[q]=cap[q]?cap[q]*2:1024;L[q]=realloc(L[q],cap[q]*sizeof(Op));} L[q][cnt[q]++]=x;}
 }
 uint32_t cur=Q; long idx=(long)cnt[cur]-1; int steps=0;
 while(idx>=0&&steps<maxsteps){Op x=L[cur][idx];
  int role=-1;for(int j=0;j<x.nq;j++)if(x.q[j]==cur)role=j;
  int write=0; // targets: 0x11 X(q0),0x12 R,0x50 HMR, 0x21 CX target q1, 0x22 SWAP both, 0x31 CCX target q2, 0x32 CSWAP q1,q2
  if((x.b==0x11||x.b==0x12||x.b==0x50)&&role==0)write=1;
  if(x.b==0x21&&role==1)write=1; if(x.b==0x31&&role==2)write=1; if(x.b==0x32&&role>=1)write=1;
  if(x.b==0x22){uint32_t o=x.q[0]==cur?x.q[1]:x.q[0]; printf("%u SWAP q%u<-q%u%s\n",x.k,cur,o,x.c>=0?" COND":""); 
     // find position of this op in partner list
     long j=(long)cnt[o]-1; while(j>=0&&L[o][j].k!=x.k)j--; cur=o; idx=j-1; steps++; continue;}
  if(write){printf("%u d%d WRITE b%02x q%u q%u q%u role %d%s\n",x.k,x.d,x.b,x.q[0],x.q[1],x.q[2],role,x.c>=0?" COND":""); steps++;
     if(x.b==0x12||x.b==0x50) break; }
  idx--;
 }
 return 0;}
