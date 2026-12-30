// Center, not footprint, selects the receiving terrace. The shadow map
// contains all terraces, so comparison taps may straddle a step.
int levelCount(int scene) {return scene==0 || scene==1 || scene==4 ? 3 : 6;}
int spacing(int scene) {return scene==1 || scene==3 ? 20 : scene==6 ? 40 : 256;}
int terrace(int2 p,int scene) {
    int k=((p.x>>6)+2*(p.y>>6))%levelCount(scene);
    if(scene!=7) return k*spacing(scene);
    return k==0 ? 0 : k==1 ? 12 : k==2 ? 60 : k==3 ? 85 : k==4 ? 500 : 2000;
}
// Count distinct possible thresholds strictly below h. The four terms
// for the irregular case correspond to four disjoint merged intervals.
int rankOf(int h,int scene) {
    int a=max(0,h-45);
    if(scene==7)
        return min(a,52)+clamp(a-60,0,65)+clamp(a-500,0,40)+clamp(a-2000,0,40);
    int step=spacing(scene);
    if(step<=40) return min(a,40+(levelCount(scene)-1)*step);
    return min(levelCount(scene)*40,40*(a>>8)+min(40,a&255));
}
int heightAt(int2 p,int scene,int t) {
    return terrace(p,scene)+occluderAt(p,scene,t);
}
