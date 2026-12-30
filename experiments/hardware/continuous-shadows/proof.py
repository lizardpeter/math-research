"""Exact rational tests for perspective depth and conservative receiver intervals."""
from fractions import Fraction as Q
from random import Random


def require(value, message):
    if not value:
        raise ArithmeticError(message)


def run():
    rng=Random(47131)
    pinned=uniform=failed=0
    for side in (256,512,1024):
        for block,pad in ((32,15),(128,63)):
            for p in range(side):
                a=max(p-pad,0)//block
                b=min(p+pad,side-1)//block
                require(0<=b-a<=1,"more than two blocks per axis")
    for trial in range(4096):
        near=Q(rng.choice([1,2,5,8]),64)
        far=Q(rng.choice([16,32,48,96]))
        A=far/(far-near)
        L=near*A
        side=rng.choice([256,512,1024])
        spread=Q(rng.randint(1,16),4)
        source=Q(rng.randint(1,64),256)
        z=Q(rng.randint(64,int(128*far)),128)
        gradient=Q(rng.randint(0,128),64)*z*spread

        def project(x):
            return max(0,min(1,A-L/max(near,x)))

        def pixels(delta):
            return max(Q(1),min(Q(side,10),delta))

        depths=[Q(rng.randint(int(128*near),int(128*far)),128)
                for i in range(1+(trial%16))]
        low=project(min(depths))
        high=project(max(depths))
        subset=[] if trial%17==0 else depths[trial%2::2]
        if subset:
            mean=sum(subset)/len(subset)
            raw=source*side*(z-mean)/(spread*z*mean)
            require(raw==source*side*(project(z)-project(mean))/(spread*L),"projection identity")
            actual=pixels(raw)
        else:
            actual=Q(1)
        limit=pixels(source*side*(project(z)-low)/(spread*L))
        require(actual<=limit,"blocker mean")
        pinned+=limit==1
        midpoint=pixels(source*side*(project(z)-(low+high)/2)/(spread*L))
        failed+=midpoint==1 and actual>1

        plane=z-spread*z/side
        lower=project(plane-gradient*limit/side)
        upper=project(plane+gradient*limit/side)
        if low>=upper or high<lower:
            uniform+=1
            for k in (-1,0,1):
                compare=project(plane+k*gradient*actual/side)
                require(lower<=compare<=upper,"slope envelope")
                require((low>=upper and low>=compare) or (high<lower and high<compare),"visibility")
    require(min(pinned,uniform,failed)>0,"unchallenged property")
    print("4096 rational cases, floor",pinned,"uniform",uniform,"invalid midpoint floors",failed)


if __name__=="__main__":
    run()
