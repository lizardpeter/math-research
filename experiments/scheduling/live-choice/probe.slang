[shader("compute")] [numthreads(128,1,1)]
void probe(uint3 group:SV_GroupID, uint lane:SV_GroupIndex) {
    uint r=group.x/samplesPerRegion;
    uint t=strip(r,group.x%samplesPerRegion);
    uint2 p=origin(r)+uint2(t&3,t>>2)*uint2(32,4)+uint2(lane&31,lane>>5);
    int h=int(surface[p.y*width+p.x].x);
    tileInput[lane]=uint2(h,0);
    if(lane==0) failures=0;
    GroupMemoryBarrierWithGroupSync();

    int x=int(p.x&3), y=int(p.y&3);
    uint j=lane&28u;
    int4 z=int4(tileInput[j].x,tileInput[j+3].x,tileInput[j+96].x,tileInput[j+99].x);
    int band=min(x,3-x)+2*min(y,3-y);
    uint bits=0;
    if(band!=0 && !eligible(z,h,int2(x,y))) bits=1u<<uint(band);
#ifndef CORNER_ONLY
    bool row=horizontal(lane&31);
    int i=row?x:y;
    int step=row?1:32;
    int k=int(lane)-step*i;
    if(i>0 && i<3 && !approved(int(tileInput[k].x),int(tileInput[k+3*step].x),h,i))
        bits|=1u<<uint(i+3);
#endif
    if(bits!=0) InterlockedOr(failures,bits);
    GroupMemoryBarrierWithGroupSync();
    if(lane==0) votes[group.x]=countbits(failures&14u)+1024*countbits(failures&48u);
}
