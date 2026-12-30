// MODE 1 extrema, 2 corner plane, 3 both, 4 packed both,
// 5 inset plane, 6 median plane. 0 and 7 are direct controls.
[[vk::binding(0,0)]] StructuredBuffer<int4> baseDepth;
[[vk::binding(1,0)]] StructuredBuffer<int> receivers;
[[vk::binding(3,0)]] RWStructuredBuffer<int> result;
[[vk::binding(4,0)]] RWStructuredBuffer<int> summary;
static const uint N=131072;
static const uint WORDS=MODE==1 ? 2 : MODE==3 ? 6 : 4;
static const int SCALE=MODE==5 ? 5 : 7;
uint slot(uint i,uint k){return (i & ~31u)*k+(i&31u);}
uint tile(uint i){return (i & ~31u)*16+(i&31u)*2;}
int med(int a,int b,int c){return max(min(a,b),min(max(a,b),c));}

[shader("compute")] [numthreads(128,1,1)]
void build(uint3 t:SV_DispatchThreadID){
    uint i=t.x,p=tile(i),s=slot(i,WORDS);
    int dx=0,dy=0;
#if MODE == 5
    int d=baseDepth[p+64].y;
    dx=baseDepth[p+65].z-d;
    dy=baseDepth[p+384].y-d;
#elif MODE != 1
    int d=baseDepth[p].x;
    dx=baseDepth[p+1].w-d;
    dy=baseDepth[p+448].x-d;
#if MODE == 6
    dx=med(dx,baseDepth[p+193].w-baseDepth[p+192].x,
              baseDepth[p+449].w-baseDepth[p+448].x);
    dy=med(dy,baseDepth[p+448].w-baseDepth[p].w,
              baseDepth[p+449].w-baseDepth[p+1].w);
#endif
#endif
    int lo=0x7fffffff,hi=-0x7fffffff,light=lo,dark=hi;
    [loop] for(int y=0;y<8;y++){
        [ForceUnroll] for(int j=0;j<2;j++){
            int4 v=baseDepth[p+y*64+j];
            int4 e=SCALE*v-dx*(int4(0,1,2,3)+4*j)-dy*y;
            [ForceUnroll] for(int z=0;z<4;z++){
                light=min(light,v[z]);
                dark=max(dark,v[z]);
                lo=min(lo,e[z]);
                hi=max(hi,e[z]);
            }
        }
    }
#if MODE == 1
    summary[s]=light; summary[s+32]=dark;
#else
    summary[s]=lo; summary[s+32]=hi;
#if MODE == 4
    summary[s+64]=int((uint(dx)&65535u)|(uint(dy)<<16));
    summary[s+96]=int(uint(light)|(uint(dark)<<16));
#else
    summary[s+64]=dx; summary[s+96]=dy;
#if MODE == 3
    summary[s+128]=light; summary[s+160]=dark;
#endif
#endif
#endif
}

int classify(uint i,int3 r){
    uint s=slot(i,WORDS);
    bool positive=false, negative=false;
#if MODE != 1
    int dx=summary[s+64],dy=summary[s+96];
#if MODE == 4
    dy=dx>>16;
    dx=int(uint(dx)<<16)>>16;
#endif
    dx-=SCALE*r.y;dy-=SCALE*r.z;
    int lo=summary[s]-SCALE*r.x+7*(min(dx,0)+min(dy,0));
    int hi=summary[s+32]-SCALE*r.x+7*(max(dx,0)+max(dy,0));
    positive=lo>=0; negative=hi<0;
#endif
#if MODE == 1 || MODE == 3 || MODE == 4
#if MODE == 4
    uint packed=uint(summary[s+96]);
    int mn=int(packed&65535u),mx=int(packed>>16);
#else
    int mn=summary[s+(WORDS-2)*32],mx=summary[s+(WORDS-1)*32];
#endif
    positive=positive || mn>=r.x+7*(max(r.y,0)+max(r.z,0));
    negative=negative || mx<r.x+7*(min(r.y,0)+min(r.z,0));
#endif
    return positive?64:(negative?0:-1);
}

[shader("compute")] [numthreads(128,1,1)]
void query(uint3 t:SV_DispatchThreadID){
    uint q=t.x,id=q&(N-1),s=slot(q,3);
    int3 r=int3(receivers[s],receivers[s+32],receivers[s+64]);
#if MODE != 0 && MODE != 7
    int answer=classify(id,r);
#if AUDIT
    result[q]=answer;
    return;
#else
    if(answer>=0){result[q]=answer;return;}
#endif
#endif
#if !AUDIT
    uint p=tile(id);
    int4 count=0;
#if MODE == 7
    [ForceUnroll]
#else
    [loop]
#endif
    for(int y0=0;y0<8;y0+=2){
        [ForceUnroll]for(int j=0;j<2;j++){
            int y=y0+j;
            int start=r.x+r.z*y;
            [ForceUnroll]for(int x=0;x<8;x+=4){
                int4 v=baseDepth[p+y*64+x/4];
                [ForceUnroll]for(int k=0;k<4;k++){
#if MODE == 7
                    count[k]+=int(v[k]>=start+r.y*(x+k));
#else
                    count.x+=int(v[k]>=start+r.y*(x+k));
#endif
                }
            }
        }
    }
    result[q]=count.x+count.y+count.z+count.w;
#endif
}
