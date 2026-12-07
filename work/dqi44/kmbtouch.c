// kmbtouch c.kmb q [from to]: print ops touching qubit q (op index, depth, base op hex, qubits, own cond)
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#define IDM 0x1FFFFFFFu
int main(int argc,char**argv){int fd=open(argv[1],O_RDONLY);struct stat st;fstat(fd,&st);const uint8_t*D=mmap(0,st.st_size,PROT_READ,MAP_SHARED,fd,0);
 uint32_t Q=atoi(argv[2]); size_t A=argc>3?strtoull(argv[3],0,10):0,Bn=argc>4?strtoull(argv[4],0,10):(size_t)-1;
 const uint8_t*OPS=0;size_t NOPS=0;const uint32_t*Q3[3],*Q2[2],*Q1=0,*BT=0,*CD=0;size_t pos=104;
 while(pos<(size_t)st.st_size){uint64_t pt,pl;memcpy(&pt,D+pos,8);memcpy(&pl,D+pos+8,8);pos+=16;const void*p=D+pos;
  switch(pt){case 1:OPS=p;NOPS=pl;break;case 2:Q3[0]=p;break;case 3:Q3[1]=p;break;case 4:Q3[2]=p;break;case 5:Q2[0]=p;break;case 6:Q2[1]=p;break;case 7:Q1=p;break;case 8:BT=p;break;case 9:CD=p;break;}pos+=pl;}
 size_t i3=0,i2=0,i1=0,ib=0,ic=0;int d=0;
 for(size_t k=0;k<NOPS&&k<Bn;k++){uint8_t o=OPS[k];if(o==0x81){ic++;d++;continue;}uint8_t b=o&0x7F,nq=(o&0x30)>>4;if(b==0x01){d--;continue;}
  uint32_t q[3]={0,0,0};int cnd=-1;
  if(nq==3){for(int j=0;j<3;j++)q[j]=Q3[j][i3]&IDM;i3++;}else if(nq==2){for(int j=0;j<2;j++)q[j]=Q2[j][i2]&IDM;i2++;}else if(nq==1){q[0]=Q1[i1++]&IDM;}
  uint32_t bit=0;int hb=0;if((b>=0x40&&b<=0x42)||b==0x50){bit=BT[ib++]&IDM;hb=1;}
  if(o&0x80){cnd=CD[ic++]&IDM;}
  int hit=0;for(int j=0;j<nq;j++)if(q[j]==Q)hit=1;
  if(hit&&k>=A){printf("%zu d%d %02x",k,d,b);for(int j=0;j<nq;j++)printf(" q%u",q[j]);if(hb)printf(" b%u",bit);if(cnd>=0)printf(" if b%d",cnd);printf("\n");}
 }return 0;}
