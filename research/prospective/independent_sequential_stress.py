"""Independent synthetic stress test of group_sequential.py at 75e5fa5d.
No market inputs. Standalone; run with numpy and scipy.
"""
import numpy as np
from scipy import stats

LOOKS = np.array([3, 4, 6, 8, 10, 12])

def pathmax(x):
    cs = x.cumsum(1)
    css = (x*x).cumsum(1)
    m = cs[:, LOOKS-1]/LOOKS
    v = (css[:, LOOKS-1]-LOOKS*m*m)/(LOOKS-1)
    t = m/np.sqrt(v/LOOKS)
    return (stats.norm.isf(stats.t.sf(t, LOOKS-1))*np.sqrt(LOOKS/LOOKS[-1])).max(1)

def main():
    cal = pathmax(np.random.default_rng(20261202).normal(size=(30000,12)))
    def boundary(a):
        lo, hi = .5, 8.
        for _ in range(45):
            c = (lo+hi)/2
            if np.mean(cal>=c)>a:
                lo=c
            else:
                hi=c
        return (lo+hi)/2
    rng=np.random.default_rng(821603)
    n=50000
    def ar(rho):
        e=rng.normal(size=(n,12))
        x=e.copy()
        for j in range(1,12):
            x[:,j]=rho*x[:,j-1]+np.sqrt(1-rho*rho)*e[:,j]
        return x
    cases=[('Gaussian',rng.normal(size=(n,12))),
           ('t3',rng.standard_t(3,size=(n,12))),
           ('AR1 0.3',ar(.3)),('AR1 0.6',ar(.6)),
           ('left-skew zero mean',1-rng.exponential(size=(n,12))),
           ('right-skew zero mean',rng.exponential(size=(n,12))-1),
           ('Gaussian IC .03/.05',rng.normal(.6,1,size=(n,12)))]
    for name,x in cases:
        mx=pathmax(x)
        out=[]
        for a in [.05,.05/4]:
            k=int((mx>=boundary(a)).sum())
            ci=stats.binomtest(k,n).proportion_ci(.95,method='wilson')
            out.append(tuple(round(float(y)*100,2) for y in (k/n,ci.low,ci.high)))
        print(name,out)
    print('boundaries',boundary(.05),boundary(.05/4))

if __name__ == '__main__':
    main()
