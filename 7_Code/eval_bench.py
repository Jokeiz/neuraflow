import numpy as np, onnxruntime as ort, time, json
LOOK=8
def heat_step(u,a,dt):
    lap=(np.roll(u,1,-1)+np.roll(u,-1,-1)+np.roll(u,1,-2)+np.roll(u,-1,-2)-4*u); return u+a*dt*lap
def make_heat(n,seed,T=20,H=64,W=64,alpha=0.5,dt=0.05):
    rng=np.random.default_rng(seed); X=np.zeros((n,T,H,W),np.float32)
    xs=np.linspace(0,2*np.pi,W,endpoint=False); ys=np.linspace(0,2*np.pi,H,endpoint=False); xv,yv=np.meshgrid(xs,ys)
    for s in range(n):
        u=np.zeros((H,W),np.float32)
        for _ in range(rng.integers(2,6)):
            kx=rng.integers(1,6);ky=rng.integers(1,6);phi=rng.uniform(0,2*np.pi);amp=rng.uniform(0.2,1.0)
            u+=amp*np.sin(kx*xv+phi)*np.cos(ky*yv+phi)
        X[s,0]=u
        for t in range(1,T): X[s,t]=heat_step(X[s,t-1],alpha,dt)
    return X,dict(alpha=alpha,dt=dt)
def make_wave(n,seed,T=24,H=64,W=64,c=0.9,dt=0.04,damp=0.001):
    rng=np.random.default_rng(seed); X=np.zeros((n,T,H,W),np.float32); xs,ys=np.meshgrid(np.arange(W),np.arange(H))
    for s in range(n):
        u=np.zeros((H,W),np.float32)
        for _ in range(rng.integers(1,4)):
            cx,cy=rng.uniform(0.2,0.8,2);sig=rng.uniform(0.03,0.10)*H;d2=(xs-cx*W)**2+(ys-cy*H)**2;u+=rng.uniform(0.3,1.0)*np.exp(-d2/(2*sig*sig))
        up=u.copy();X[s,0]=u
        for t in range(1,T):
            lap=(np.roll(u,1,-1)+np.roll(u,-1,-1)+np.roll(u,1,-2)+np.roll(u,-1,-2)-4*u)
            un=(2*u-up+(c*dt)**2*lap)*(1-damp);up=u;u=un;X[s,t]=u
    return X,dict(c=c,dt=dt,damp=damp)
def rel(p,t): return np.linalg.norm((p-t).ravel())/(np.linalg.norm(t.ravel())+1e-9)

def acc(onnx_file,data):
    s=ort.InferenceSession(onnx_file,providers=['CPUExecutionProvider']); ii=s.get_inputs()[0].name; oo=s.get_outputs()[0].name
    e=[]
    for traj in data:
        T=traj.shape[0]
        for t in range(0,T-LOOK,4):
            p=s.run([oo],{ii:traj[t][None,None].astype(np.float32)})[0][0,0]
            e.append(rel(p,traj[t+LOOK]))
    e=np.array(e)
    # FNO timing
    x=data[0][0][None,None].astype(np.float32)
    for _ in range(20): s.run([oo],{ii:x})
    t0=time.perf_counter()
    for _ in range(200): s.run([oo],{ii:x})
    fno=(time.perf_counter()-t0)/200*1000
    return e,fno

def heat_solver_ms(u0,a,dt):
    t0=time.perf_counter()
    for _ in range(200):
        u=u0.copy()
        for _ in range(LOOK): u=heat_step(u,a,dt)
    return (time.perf_counter()-t0)/200*1000
def wave_solver_ms(u0,c,dt,damp):
    t0=time.perf_counter()
    for _ in range(200):
        u=u0.copy(); up=u0.copy()
        for _ in range(LOOK):
            lap=(np.roll(u,1,-1)+np.roll(u,-1,-1)+np.roll(u,1,-2)+np.roll(u,-1,-2)-4*u)
            un=(2*u-up+(c*dt)**2*lap)*(1-damp); up=u; u=un
    return (time.perf_counter()-t0)/200*1000

hd,hp=make_heat(80,123); he,hf=acc('fno_heat.onnx',hd); hs=heat_solver_ms(hd[0][0],hp['alpha'],hp['dt'])
wd,wp=make_wave(80,321); we,wf=acc('fno_wave.onnx',wd); ws=wave_solver_ms(wd[0][0],wp['c'],wp['dt'],wp['damp'])

res=[
 dict(name='Heat (diffusion)',n=len(he),mean=float(he.mean()),median=float(np.median(he)),p90=float(np.percentile(he,90)),fno_ms=hf,solver_ms=hs),
 dict(name='Wave',n=len(we),mean=float(we.mean()),median=float(np.median(we)),p90=float(np.percentile(we,90)),fno_ms=wf,solver_ms=ws),
]
json.dump(res,open('bench_results.json','w'),indent=2)
print(f"{'Equation':18}{'test pairs':12}{'mean relL2':12}{'median':10}{'90th %':10}")
for r in res: print(f"{r['name']:18}{r['n']:<12}{r['mean']*100:8.2f} %  {r['median']*100:6.2f} %  {r['p90']*100:6.2f} %")
print()
for r in res: print(f"{r['name']:18} FNO fwd {r['fno_ms']:.1f} ms | solver {LOOK} steps {r['solver_ms']:.3f} ms")
