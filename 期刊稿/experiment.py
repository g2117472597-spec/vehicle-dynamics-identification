"""Reproduce paired Monte Carlo experiments and manuscript assets.

Run from any directory with NumPy and Matplotlib installed:
    python3 experiment.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parent
DT = 0.02
TIME = np.arange(3001) * DT
MASS, INERTIA, LF, LR, SPEED = 1500.0, 2500.0, 1.2, 1.6, 15.0
N_TRIALS = 128
WINDOW = 100
THRESHOLD = 1e-6
LAMBDA_FIXED = 0.985
LAMBDA_SLOW = 0.995
LAMBDA_FAST = 0.970
FAST_STEPS = 100
TRUE_BEFORE = np.array([80.0, 90.0])
TRUE_AFTER = np.array([56.0, 67.5])
STEP = 25
PRE = (TIME >= 12) & (TIME < 17)
ERROR_WINDOW = (TIME >= 32) & (TIME < 45)
OBSERVATION_END = 52
METHODS = ("RLS", "FF-RLS", "G-FF", "G-DF")
SCENARIOS = (
    ("strong", False, 0.05, False, False),
    ("weak", True, 0.05, False, False),
    ("sensor", True, 0.10, True, False),
    ("nonlinear", True, 0.10, True, True),
    ("output_only", True, 0.10, False, False),
)
SENSOR_STD = np.array([0.0008, 0.025, 0.002])
COLORS = ("#343d47", "#2c62a0", "#ae5d25", "#00786b")
LINES = (":", "--", "-.", "-")


def steering(interrupted):
    rich = 0.03 * np.sin(2*np.pi*0.25*TIME) + 0.015 * np.sin(2*np.pi*0.8*TIME)
    if interrupted:
        return np.where((TIME >= 17) & (TIME < 31), 0.025, rich)
    return rich


def slip(delta, vy, yaw):
    return np.stack((delta-(vy+LF*yaw)/SPEED, -(vy-LR*yaw)/SPEED), axis=-1)


def plant(turn, truth, nonlinear=False, initial=(0., 0.)):
    """RK4 with zero-order-held steering and stiffness at each sample."""
    state = np.array(initial, dtype=float)
    states = np.empty((len(turn), 2))
    ay = np.empty(len(turn))
    cap = np.array([4000., 4600.])

    def derivative(x, delta, stiffness):
        alpha = slip(delta, x[0], x[1])
        force = 1000 * stiffness * alpha
        if nonlinear:
            force = cap * np.tanh(force/cap)
        acc = force.sum()/MASS
        return np.array([acc-SPEED*x[1], (LF*force[0]-LR*force[1])/INERTIA]), acc

    for k, (delta, stiff) in enumerate(zip(turn, truth)):
        states[k] = state
        d1, ay[k] = derivative(state, delta, stiff)
        d2, _ = derivative(state+DT*d1/2, delta, stiff)
        d3, _ = derivative(state+DT*d2/2, delta, stiff)
        d4, _ = derivative(state+DT*d3, delta, stiff)
        state += DT*(d1+2*d2+2*d3+d4)/6
    return states, ay


def observations(turn, states, ay, ay_std, sensor_errors, draws, sensor_scale=1.0):
    """White acceleration noise and optional synchronized regressor errors."""
    delta, vy, yaw = turn[None,:], states[:,0][None,:], states[:,1][None,:]
    if sensor_errors:
        delta = delta + sensor_scale*SENSOR_STD[0]*draws[:,:,1]
        vy = vy + sensor_scale*SENSOR_STD[1]*draws[:,:,2]
        yaw = yaw + sensor_scale*SENSOR_STD[2]*draws[:,:,3]
    return slip(delta, vy, yaw), MASS*(ay[None,:]+ay_std*draws[:,:,0])/1000


def minimum_eigenvalue(phi, window=WINDOW):
    outer = phi[:,:,:,None]*phi[:,:,None,:]
    accum = np.concatenate((np.zeros_like(outer[:,:1]), np.cumsum(outer,axis=1)),axis=1)
    matrix = (accum[:,window:]-accum[:,:-window])/window
    eigen = np.zeros(phi.shape[:2])
    eigen[:,window-1:] = np.linalg.eigvalsh(matrix)[:,:,0]
    return eigen


def estimate(phi, output, eigen, threshold=THRESHOLD, recovery_factor=LAMBDA_FAST,
             *, window=WINDOW, fast_steps=FAST_STEPS):
    """Vectorized across paired trials and four estimators."""
    nr, nt = output.shape
    phi = np.broadcast_to(phi, (nr,nt,2))
    theta = np.full((4,nr,2),60.)
    P = np.broadcast_to(1e4*np.eye(2), (4,nr,2,2)).copy()
    estimates = np.empty((4,nr,nt,2))
    gates = np.zeros((nr,nt),dtype=bool)
    fast_until = np.zeros(nr,dtype=int)
    previously_open = np.zeros(nr,dtype=bool)
    for k in range(nt):
        gate = (k < window-1) | (eigen[:,k] >= threshold)
        reopened = gate & ~previously_open & (k >= window-1)
        fast_until[reopened] = k + fast_steps
        gates[:,k] = gate
        previously_open = gate
        forgetting = np.stack((np.ones(nr), np.full(nr,LAMBDA_FIXED),
            np.full(nr,LAMBDA_FIXED), np.where(k < fast_until,recovery_factor,LAMBDA_SLOW)))
        x = phi[:,k]
        px = np.einsum('mnij,nj->mni',P,x)
        gain = px/(forgetting+np.einsum('ni,mni->mn',x,px))[:,:,None]
        innovation = output[:,k]-np.einsum('ni,mni->mn',x,theta)
        active = np.stack((np.ones(nr,dtype=bool),np.ones(nr,dtype=bool),gate,gate))
        theta += (gain*innovation[:,:,None])*active[:,:,None]
        updated = (P-gain[:,:,:,None]*px[:,:,None,:])/forgetting[:,:,None,None]
        P = np.where(active[:,:,None,None],updated,P)
        P = (P+P.swapaxes(-1,-2))/2
        estimates[:,:,k,:] = theta
    return estimates, gates


def crossing(estimate_values, step=STEP):
    end = np.searchsorted(TIME,OBSERVATION_END,side='right')
    start = np.searchsorted(TIME,step)
    good = np.all(abs(estimate_values[:,:,start:end]-TRUE_AFTER)/TRUE_AFTER<=.05,axis=-1)
    dwell = int(round(2/DT))+1
    total = np.concatenate((np.zeros_like(good[:,:,:1],dtype=int),np.cumsum(good,axis=-1)),axis=-1)
    qualifying = total[:,:,dwell:]-total[:,:,:-dwell]==dwell
    return np.where(qualifying.any(axis=-1),TIME[start+qualifying.argmax(axis=-1)]-step,np.nan)


def summarize(estimates, truth):
    spread = np.std(estimates[:,:,PRE],axis=2,ddof=1).mean(axis=-1)
    rmse = np.sqrt(np.mean((estimates[:,:,ERROR_WINDOW]-truth[ERROR_WINDOW])**2,axis=(2,3)))
    lag = crossing(estimates)
    weak_window = (TIME >= 22) & (TIME < STEP)
    drift = np.linalg.norm(estimates[:,:,weak_window][:,:,-1]
                           - estimates[:,:,weak_window][:,:,0],axis=-1)
    return spread, rmse, lag, drift


def bootstrap(change, rng):
    sample = rng.integers(0,len(change),size=(10000,len(change)))
    return np.quantile(change[sample].mean(axis=1),[.025,.975])


def print_result(key, measure):
    spread, rmse, lag, drift = measure
    for i, name in enumerate(METHODS):
        times = lag[i][np.isfinite(lag[i])]
        print(key,name,"spread/rmse/delay/pass/drift",np.mean(spread[i]),np.mean(rmse[i]),
              np.median(times) if len(times) else np.nan,len(times),np.mean(drift[i]))


def draw(sensor_result, all_results):
    (ROOT / "images").mkdir(exist_ok=True)
    zh_file = Path('/System/Library/Fonts/Supplemental/Songti.ttc')
    zh = font_manager.FontProperties(fname=str(zh_file)) if zh_file.exists() else font_manager.FontProperties(family='Noto Sans CJK SC')
    plt.rcParams.update({"font.size": 9,"axes.spines.top": False,"axes.spines.right": False,
                         "axes.axisbelow": True,"pdf.fonttype":42})
    est, truth, eigen, gates, turn = sensor_result
    fig, axes = plt.subplots(4,1,figsize=(7.1,6.3),sharex=True,layout="constrained")
    axes[0].plot(TIME,1000*turn,c=COLORS[0],lw=1)
    axes[0].set_ylabel('转角 (mrad)',fontproperties=zh)
    axes[1].semilogy(TIME,np.maximum(np.median(eigen,axis=0),1e-8),c=COLORS[-1],lw=1.15)
    axes[1].axhline(THRESHOLD,c='#7b7370',ls='--',lw=.9)
    axes[1].set_ylabel('最小特征值',fontproperties=zh)
    for a, ax in enumerate(axes[2:]):
        ref = truth[:,a]
        ax.fill_between(TIME,ref*.95,ref*1.05,color='#dfe8ed',linewidth=0)
        ax.plot(TIME,ref,c='#111111',lw=1.1,drawstyle='steps-post',label='设定值')
        for index, (label,c,line) in enumerate(zip(METHODS,COLORS,LINES)):
            ax.plot(TIME,np.median(est[index,:,:,a],axis=0),c=c,ls=line,lw=1.2,label=label)
        q = np.quantile(est[-1,:,:,a],[.1,.9],axis=0)
        ax.fill_between(TIME,*q,color=COLORS[-1],alpha=.13,linewidth=0)
        ax.set_ylabel(('前轴' if a==0 else '后轴')+' (kN/rad)',fontproperties=zh)
    for ax in axes:
        ax.axvspan(17,31,color='#dfe3e4',alpha=.30,zorder=0)
        ax.axvline(STEP,c='#7f8788',ls=':',lw=.85)
        ax.grid(color='#dce3e6',lw=.5)
    axes[-1].set(xlim=(9,52))
    axes[-1].set_xlabel('时间 (s)',fontproperties=zh)
    axes[0].legend(*axes[2].get_legend_handles_labels(),ncol=5,loc='upper center',
                   bbox_to_anchor=(.5,1.26),frameon=False,prop=zh)
    fig.savefig(ROOT/'images'/'trajectory.png',dpi=260)
    plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(7.1,2.45),layout="constrained")
    all_results = {key: value for key, value in all_results.items() if key != "output_only"}
    idx = np.arange(len(all_results))
    for j, (name,color) in enumerate(zip(METHODS,COLORS)):
        where = idx+(j-1.5)*.18
        vals = [case[1][j] for case in all_results.values()]
        means = np.array([x.mean() for x in vals])
        bounds = np.array([np.quantile(x,[.1,.9]) for x in vals]).T
        axes[0].vlines(where,bounds[0],bounds[1],color=color,linewidth=1)
        axes[0].plot(where,means,'o',color=color,ms=4,label=name)
        axes[1].bar(where,[np.mean(np.isfinite(case[2][j]))*100 for case in all_results.values()],
                    width=.16,color=color,label=name)
    for ax in axes:
        ax.set_xticks(idx,['持续转向','转角保持','传感器噪声','轮胎饱和'],fontproperties=zh)
        ax.grid(axis='y',color='#dce3e6',lw=.55)
    axes[0].set_ylabel('参数 RMSE (kN/rad)',fontproperties=zh)
    axes[1].set_ylabel('跟踪达标率 (%)',fontproperties=zh)
    axes[1].set_ylim(0,107)
    axes[0].legend(ncol=2,frameon=False,fontsize=8)
    fig.savefig(ROOT/'images'/'monte_carlo.png',dpi=260)
    plt.close(fig)


def main():
    rng = np.random.default_rng(20261205)
    draws = rng.standard_normal((N_TRIALS,len(TIME),4))
    truth = np.where((TIME>=STEP)[:,None],TRUE_AFTER,TRUE_BEFORE)
    results = {}
    rows = []
    for key, interrupted, ay_std, sensor_errors, nonlinear in SCENARIOS:
        turn = steering(interrupted)
        state, ay = plant(turn,truth,nonlinear)
        phi, output = observations(turn,state,ay,ay_std,sensor_errors,draws)
        phi = np.broadcast_to(phi,(N_TRIALS,len(TIME),2))
        eigen = minimum_eigenvalue(phi)
        est, gate = estimate(phi,output,eigen)
        results[key] = summarize(est,truth)
        print_result(key,results[key])
        if key == 'sensor':
            sensor = est,truth,eigen,gate,turn
            gap = (TIME>=22)&(TIME<25)
            rich = (TIME>=12)&(TIME<17)
            print('eigen rich/weak median',np.median(eigen[:,rich]),np.median(eigen[:,gap]))
            reopened = (TIME>=31)&gate
            print('reopened quantiles',np.quantile(TIME[reopened.argmax(axis=1)],[0,.5,1]))
            print('gated closed proportion',np.mean(~gate[:,gap]))
            slow, _ = estimate(phi,output,eigen,recovery_factor=LAMBDA_SLOW)
            ablation = tuple(value[3] for value in summarize(slow,truth))
            times = ablation[2][np.isfinite(ablation[2])]
            print('slow only',np.mean(ablation[0]),np.mean(ablation[1]),
                  np.median(times) if len(times) else np.nan,len(times),np.mean(ablation[3]))
            for threshold in (5e-7,2e-6,5e-6):
                sub, _ = estimate(phi,output,eigen,threshold)
                s,r,l,d = summarize(sub,truth)
                t=l[3][np.isfinite(l[3])]
                print('threshold',threshold,r[3].mean(),len(t),np.median(t) if len(t) else np.nan)
        if nonlinear:
            true_alpha = slip(turn,state[:,0],state[:,1])
            print('nonlinear peak slip radians',np.max(np.abs(true_alpha),axis=0))
        diff = results[key][1][3]-results[key][1][1]
        print('paired rmse diff',key,np.mean(diff),bootstrap(diff,rng))
        passed = np.isfinite(results[key][2]).astype(int)
        delta = passed[3] - passed[1]
        print('paired success diff',key,np.mean(delta),bootstrap(delta,rng))
        if key == 'sensor':
            drift = results[key][3][1]
            print('sensor FF-RLS drift quantiles',np.quantile(drift,[.1,.5,.9]))
            for shifted_step in (22,28):
                shifted_truth = np.where((TIME>=shifted_step)[:,None],TRUE_AFTER,TRUE_BEFORE)
                shifted_state, shifted_ay = plant(turn,shifted_truth)
                shifted_phi, shifted_output = observations(turn,shifted_state,shifted_ay,ay_std,True,draws)
                shifted_est, _ = estimate(shifted_phi,shifted_output,minimum_eigenvalue(shifted_phi))
                shifted_lag = crossing(shifted_est,shifted_step)
                good_lag = shifted_lag[3][np.isfinite(shifted_lag[3])]
                print('shifted step',shifted_step,'passed',np.isfinite(shifted_lag).sum(axis=1),
                      'G-DF median time',np.median(good_lag) if len(good_lag) else np.nan)
        for j, method in enumerate(METHODS):
            s,r,l,d=results[key]
            for k in range(N_TRIALS):
                rows.append((key,method,k+1,s[j,k],r[j,k],l[j,k],d[j,k]))
    draw(sensor,results)
    for k in range(N_TRIALS):
        rows.append(("sensor","G-SF",k+1,*(x[k] for x in ablation)))
    with (ROOT/'trial_metrics.csv').open('w') as f:
        f.write('scenario,method,trial,pre_std,post_rmse,delay_s,pre_hold_drift\n')
        for row in rows:
            f.write(','.join(map(str,row))+'\n')


if __name__ == '__main__':
    main()
