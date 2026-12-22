"""Independent-seed robustness, algorithm sensitivity and prediction tests."""
import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from experiment import (
    COLORS, DT, INERTIA, LF, LR, MASS, METHODS, N_TRIALS, ROOT, SPEED, TIME,
    TRUE_AFTER, TRUE_BEFORE, bootstrap, estimate, minimum_eigenvalue,
    observations, plant, slip, steering, summarize,
)

SEED = 20261217
TRUTH = np.where((TIME >= 25)[:, None], TRUE_AFTER, TRUE_BEFORE)
HELD = (TIME >= 22) & (TIME < 25)
READOUT = np.searchsorted(TIME, 47.0)
TRIAL_COLUMNS = [
    "experiment", "setting", "method", "trial", "pre_std", "post_rmse",
    "delay_s", "drift", "hold_gate_open", "prediction_rmse", "relative_rmse",
    "open_ay_rmse", "open_yaw_rmse", "stable",
]


def colored_draws(white, tau=0.20):
    coef = np.exp(-DT / tau)
    innovation = np.sqrt(1 - coef**2)
    result = white.copy()
    for k in range(1, len(TIME)):
        result[:, k] = coef * result[:, k-1] + innovation * white[:, k]
    return result


def transfer_error(estimates):
    """Conditional acceleration prediction using an independent maneuver."""
    t = TIME[:601]
    delta = .023*np.sin(2*np.pi*.36*t) + .011*np.sin(2*np.pi*.67*t + .45)
    truth = np.broadcast_to(TRUE_AFTER, (len(t), 2))
    states, ay = plant(delta, truth)
    phi = slip(delta, states[:, 0], states[:, 1])
    predicted = (1000/MASS) * np.einsum("ti,mni->mnt", phi, estimates[:, :, READOUT])
    return np.sqrt(np.mean((predicted-ay)**2, axis=-1))


def response_error(estimates):
    """Open-loop response transfer, with an explicit continuous stability check."""
    t = TIME[:601]
    delta = .023*np.sin(2*np.pi*.36*t) + .011*np.sin(2*np.pi*.67*t + .45)
    reference, acceleration = plant(delta, np.broadcast_to(TRUE_AFTER, (len(t), 2)))
    stiffness = 1000 * estimates[:, :, READOUT]
    cf, cr = stiffness[..., 0], stiffness[..., 1]
    split = LR*cr - LF*cf
    a11 = -(cf+cr)/(MASS*SPEED)
    a12 = -SPEED+split/(MASS*SPEED)
    a21 = split/(INERTIA*SPEED)
    a22 = -(LF**2*cf+LR**2*cr)/(INERTIA*SPEED)
    stable = (a11+a22 < 0) & (a11*a22-a12*a21 > 0)
    ay_error = np.full(stable.shape,np.nan)
    yaw_error = np.full(stable.shape,np.nan)
    state = np.zeros((stable.sum(),2))
    cf, cr = cf[stable], cr[stable]
    sum_ay = np.zeros(len(state))
    sum_yaw = np.zeros(len(state))

    def derivative(x, turn):
        alpha = slip(turn, x[:, 0], x[:, 1])
        force_front, force_rear = cf*alpha[:, 0], cr*alpha[:, 1]
        ay = (force_front+force_rear)/MASS
        dx = np.column_stack((ay-SPEED*x[:, 1],(LF*force_front-LR*force_rear)/INERTIA))
        return dx, ay

    for turn, yaw_ref, ay_ref in zip(delta, reference[:, 1], acceleration):
        d1, ay = derivative(state, turn)
        sum_ay += (ay-ay_ref)**2
        sum_yaw += (state[:, 1]-yaw_ref)**2
        d2, _ = derivative(state+DT*d1/2,turn)
        d3, _ = derivative(state+DT*d2/2,turn)
        d4, _ = derivative(state+DT*d3,turn)
        state += DT*(d1+2*d2+2*d3+d4)/6
    ay_error[stable] = np.sqrt(sum_ay/len(t))
    yaw_error[stable] = np.sqrt(sum_yaw/len(t))
    return ay_error, yaw_error, stable


def run_case(turn, state, ay, draws, *, sensor_scale=1., window=100, fast_steps=100):
    phi, output = observations(turn, state, ay, .10, True, draws, sensor_scale)
    estimates, gate = estimate(phi, output, minimum_eigenvalue(phi, window),
                               window=window, fast_steps=fast_steps)
    spread, rmse, delay, drift = summarize(estimates, TRUTH)
    relative = np.sqrt(np.mean(((estimates[:, :, READOUT]-TRUE_AFTER)/TRUE_AFTER)**2, axis=-1))
    return (spread, rmse, delay, drift, np.mean(gate[:, HELD], axis=-1),
            transfer_error(estimates), relative, *response_error(estimates))


def summarize_cases(results, rng):
    rows = []
    for (group, item), record in results.items():
        spread, rmse, delay, drift, gate, prediction, relative, open_ay, open_yaw, stable = record
        for i, method in enumerate(METHODS):
            times = delay[i, np.isfinite(delay[i])]
            opened = gate.mean() if i >= 2 else 1.
            print(group, item, method, *(f"{x:.4g}" for x in (
                spread[i].mean(), rmse[i].mean(), len(times),
                np.median(times) if times.size else np.nan, drift[i].mean(),
                opened, np.median(prediction[i]), np.median(relative[i]),
                np.median(open_ay[i,stable[i]]), np.median(open_yaw[i,stable[i]]), stable[i].sum()
            )))
            for trial in range(N_TRIALS):
                is_open = gate[trial] if i >= 2 else 1.
                rows.append((group,item,method,trial+1,spread[i,trial],rmse[i,trial],
                             delay[i,trial],drift[i,trial],is_open,
                             prediction[i,trial],relative[i,trial],open_ay[i,trial],open_yaw[i,trial],int(stable[i,trial])))
        if group == "regressor noise" or group == "temporal noise":
            delta = np.isfinite(delay[3]).astype(float) - np.isfinite(delay[1])
            print("delta success",group,item,delta.mean(),bootstrap(delta,rng))
            paired = prediction[3] - prediction[1]
            print("delta prediction",group,item,paired.mean(),bootstrap(paired,rng))
            print("prediction quantiles",np.quantile(prediction, [.1,.5,.9], axis=1))
    with (ROOT/"extended_metrics.csv").open("w",newline="") as out:
        writer = csv.writer(out)
        writer.writerow(TRIAL_COLUMNS)
        writer.writerows(rows)


def draw(results):
    cjk = "/System/Library/Fonts/Supplemental/Songti.ttc"
    try:
        font_manager.get_font(cjk)
        cn = font_manager.FontProperties(fname=cjk)
    except FileNotFoundError:
        cn = font_manager.FontProperties(family="Noto Sans CJK SC")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.95), layout="constrained")
    scales = [0, .5, 1, 1.5, 2]
    noise = [results[("regressor noise", str(s))] for s in scales]
    for index in (1,2,3):
        axes[0].plot(scales,[100*np.mean(np.isfinite(r[2][index])) for r in noise],
                     "o-", color=COLORS[index], label=METHODS[index], ms=4)
        axes[1].plot(scales,[np.median(r[5][index]) for r in noise],
                     "o-", color=COLORS[index], label=METHODS[index], ms=4)
    for ax, ylabel in zip(axes, ("双轴持续达标率 (%)", "条件预测 RMSE 中位数 (m/s²)")):
        ax.set_xticks(scales)
        ax.set_xlabel("回归量传感器误差倍率", fontproperties=cn)
        ax.set_ylabel(ylabel, fontproperties=cn)
        ax.grid(color="#dce3e6", lw=.5)
        ax.legend(frameon=False,fontsize=8)
    axes[0].set_ylim(-3,105)
    fig.savefig(ROOT/"images"/"noise_transfer.png",dpi=240)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")
    for ax, group, settings, unit in [
        (axes[0], "window", [50,100,150,200], "信息窗口长度 (s)"),
        (axes[1], "fast duration", [0,50,100,150,200], "快档持续时间 (s)"),
    ]:
        record = [results[(group,str(setting))] for setting in settings]
        times = [setting*DT for setting in settings]
        secondary = ax.twinx()
        ax.plot(times,[100*np.mean(np.isfinite(r[2][3])) for r in record],
                "o-", color=COLORS[3], label="双轴达标率")
        secondary.plot(times,[r[1][3].mean() for r in record],
                       "s--", color=COLORS[1], label="刚度 RMSE")
        ax.set_xticks(times)
        ax.set_xlabel(unit,fontproperties=cn)
        ax.set_ylabel("达标率 (%)",fontproperties=cn)
        secondary.set_ylabel("RMSE (kN/rad)")
        ax.set_ylim(0,105)
        ax.grid(axis="y",color="#dce3e6",lw=.5)
        lines = ax.get_lines() + secondary.get_lines()
        ax.legend(lines, [line.get_label() for line in lines],prop=cn,
                  loc="lower left",frameon=False)
    fig.savefig(ROOT/"images"/"window_duration.png",dpi=240)
    plt.close(fig)


def main():
    rng = np.random.default_rng(SEED)
    draws = rng.standard_normal((N_TRIALS,len(TIME),4))
    turn = steering(True)
    state, ay = plant(turn, TRUTH)
    results = {}
    for scale in (0,.5,1,1.5,2):
        results[("regressor noise",str(scale))] = run_case(turn,state,ay,draws,sensor_scale=scale)
    for window in (50,100,150,200):
        results[("window",str(window))] = (results[("regressor noise","1")] if window==100
                                          else run_case(turn,state,ay,draws,window=window))
    for duration in (0,50,100,150,200):
        results[("fast duration",str(duration))] = (results[("regressor noise","1")] if duration==100
                                                    else run_case(turn,state,ay,draws,fast_steps=duration))
    results[("temporal noise","white")] = results[("regressor noise","1")]
    results[("temporal noise","AR(1)")] = run_case(turn,state,ay,colored_draws(draws))
    summarize_cases(results,rng)
    draw(results)


if __name__ == "__main__":
    main()
