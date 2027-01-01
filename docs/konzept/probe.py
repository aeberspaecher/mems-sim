"""Concept probe: plate on four clamped-guided beams. Modes, acceleration load, residual stress."""
import numpy as np, scipy.sparse.linalg as sl
from skfem import *
from skfem.helpers import *
L,M=150.,100.; c=M/2-5; RHO=2330e-18; NU=.22     # um, uN, MPa, kg
def ax(pts,h):
    o=[pts[0]]
    for a,b in zip(pts[:-1],pts[1:]): o+=list(np.linspace(a,b,max(1,int(np.ceil((b-a)/h-1e-9)))+1)[1:])
    return np.array(o)
class Model:
    def __init__(s,w=2.,t=2.,E=160e3,h=10.,hp=20.):
        X=np.r_[ax([-50-L,-50],h),ax([-50,50],hp)[1:],ax([50,50+L],h)[1:]]
        Y=ax([-50,-c-w/2,-c+w/2,c-w/2,c+w/2,50],hp)
        m=MeshHex.init_tensor(X,Y,np.array([0,t])); q=m.p[:,m.t].mean(1)
        s.m=m=m.restrict(np.nonzero((abs(q[0])<50)|(abs(abs(q[1])-c)<w/2))[0])
        s.b=b=Basis(m,ElementVector(ElementHex2()),intorder=4)
        s.la=E*NU/(1+NU)/(1-2*NU);s.mu=E/2/(1+NU)
        s.K=BilinearForm(lambda u,v,_: s.la*div(u)*div(v)+2*s.mu*ddot(sym_grad(u),sym_grad(v))).assemble(b).tocsc()
        s.M=BilinearForm(lambda u,v,_: RHO*dot(u,v)).assemble(b).tocsc()
        s.D=b.get_dofs(lambda x: abs(abs(x[0])-50-L)<1e-6).flatten();s.I=b.complement_dofs(s.D)
    def static(s,f): 
        u=np.zeros(s.b.N);u[s.I]=sl.spsolve(s.K[s.I][:,s.I],f[s.I]);return u
    def stress(s,u):
        e=sym_grad(s.b.interpolate(u));tr=e[0,0]+e[1,1]+e[2,2]
        S=2*s.mu*e
        for i in range(3): S[i,i]+=s.la*tr
        return S
    def modes(s,s0=0.,k=4):
        K=s.K
        if s0:
            f=LinearForm(lambda v,_: -s0*(grad(v)[0,0]+grad(v)[1,1])).assemble(s.b)
            S=s.stress(s.static(f));S[0,0]+=s0;S[1,1]+=s0
            K=K+BilinearForm(lambda u,v,w: sum(S[i,j]*grad(u)[a,i]*grad(v)[a,j] for i in range(3) for j in range(3) for a in range(3))).assemble(s.b).tocsc()
        lam,V=sl.eigsh(K[s.I][:,s.I],k,s.M[s.I][:,s.I],sigma=0)
        o=np.argsort(lam);U=np.zeros((s.b.N,k));U[s.I]=V[:,o];return np.sqrt(np.maximum(lam[o],0))/2/np.pi,U
    def inplane(s,s0=0.):
        f,U=s.modes(s0)
        frac=[(U[s.b.nodal_dofs[1],i]**2).mean()/sum((U[s.b.nodal_dofs[j],i]**2).mean() for j in range(3)) for i in range(4)]
        return f[int(np.argmax(frac))]   # translation along y
def beam(w=2.,t=2.,E=160e3,s0=0.):
    k=4*(E*t*w**3/L**3+6/5*s0*w*t/L);return np.sqrt(k/(RHO*t*(1e4+4*w*L*13/35)))/2/np.pi


if __name__ == "__main__":                       # etwa eine Minute; schreibt probe.npz
    stresses = [-20, -15, -10, -5, 0, 5, 10, 20]
    fs = np.array([(Model().inplane(s), beam(s0=s)) for s in stresses])
    W, S = [1.6, 1.8, 2., 2.2, 2.4], [-20, -10, 0]
    F = np.array([[Model(w).inplane(s) for s in S] for w in W])
    print(fs, F, sep="\n")
    np.savez("probe.npz", s=stresses, fs=fs, W=W, S=S, F=F)
