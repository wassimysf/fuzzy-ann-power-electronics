import numpy as np, pickle, sys, json
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
MODE = sys.argv[1] if len(sys.argv) > 1 else 'paper'
OUT = '../figs/'
COL = {'PI': '#4d4d4d', 'PI-opt': '#9a9a9a', 'FLC': '#f47230', 'NN-MPC': '#257de0', 'ANN': '#008a17'}
LBL = {'PI': 'PI (robust)', 'PI-opt': 'PI (sim.-opt.)', 'FLC': 'Fuzzy (Mamdani)', 'NN-MPC': 'NN-MPC', 'ANN': 'ANN policy'}
if MODE == 'paper':
    plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 7.5, 'axes.labelsize': 7.5,
                         'legend.fontsize': 6.5, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'lines.linewidth': 1.0,
                         'axes.linewidth': 0.5, 'grid.linewidth': 0.3, 'savefig.dpi': 300})
    W1, W2, EXT = 3.45, 7.1, '.pdf'
else:
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13, 'axes.labelsize': 13, 'legend.fontsize': 11.5,
                         'xtick.labelsize': 11.5, 'ytick.labelsize': 11.5, 'lines.linewidth': 2.0, 'axes.linewidth': 0.8, 'savefig.dpi': 200})
    W1, W2, EXT = 6.4, 12.0, '.png'
def style(ax):
    ax.grid(True, color='#e5e5e5'); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.tick_params(colors='#333333', length=2)
def save(fig, name):
    fig.savefig(OUT + name + ('' if MODE == 'paper' else '_slide') + EXT, bbox_inches='tight', pad_inches=0.02); plt.close(fig)

B = pickle.load(open('../data/bench.pkl', 'rb'))
MAIN = ['PI', 'FLC', 'NN-MPC', 'ANN']

# ---------- Fig: transients (load, line, corner) ----------
def transients():
    tests = [('load', 'Load steps 50→100→25 % ($V_{in}$=24 V)'), ('line', 'Line steps 24→18→30 V (full load)'),
             ('corner', 'Worst corner: $V_{in}$=18 V, L+30 %, C−30 %, load steps')]
    if MODE != 'paper':
        tests = [('load', 'Load 50→100 %|Load 100→25 %'), ('line', 'Line 24→18 V|Line 18→30 V'), ('corner', 'Worst corner: load ↑|Worst corner: load ↓')]
    if MODE == 'paper':
        fig, axs = plt.subplots(3, 2, figsize=(W2, 4.3), gridspec_kw=dict(hspace=0.55, wspace=0.18))
    else:
        fig, axs = plt.subplots(3, 2, figsize=(W2, 7.0), gridspec_kw=dict(hspace=0.6, wspace=0.15))
    for row, (tn, title) in enumerate(tests):
        for colw, (t0, t1) in enumerate([(0.004, 0.012), (0.034, 0.042)]):
            ax = axs[row, colw]; style(ax)
            for n in MAIN:
                r = B[(n, tn)]['r']; m = (r['t'] >= t0) & (r['t'] <= t1)
                ax.plot((r['t'][m]-t0)*1e3, r['v'][m], color=COL[n], label=LBL[n], lw=plt.rcParams['lines.linewidth']*(1.3 if n == 'ANN' else 1))
            ax.axhline(48, color='#888888', lw=0.5, ls='--')
            ax.set_xlim(0, (t1-t0)*1e3)
            if colw == 0: ax.set_ylabel('$v_o$ (V)')
            if row == 2: ax.set_xlabel('time after event (ms)  [event at 1 ms]')
            if MODE == 'paper': ax.set_title(title + ('  — step 1' if colw == 0 else '  — step 2'), fontsize=plt.rcParams['font.size']*0.9, loc='left')
            else: ax.set_title(title.split('|')[colw], fontsize=plt.rcParams['font.size'], loc='left')
    axs[0, 0].legend(ncol=4, loc='lower left', bbox_to_anchor=(0.0, 1.22), frameon=False)
    save(fig, 'fig_transients')

# ---------- Fig: FLC design ----------
def flc_fig():
    from ctrl_set import flc_final
    from controllers import FuzzySets, Uout_mf, RULES, LABELS
    fl = flc_final()
    fig = plt.figure(figsize=(W2, 2.2) if MODE == 'paper' else (W2, 4.2))
    ax1 = fig.add_subplot(1, 3, 1); ax2 = fig.add_subplot(1, 3, 2); ax3 = fig.add_subplot(1, 3, 3, projection='3d')
    x = np.linspace(-1, 1, 401); mf_cols = ['#257de0', '#6aa7ec', '#4d4d4d', '#f6a072', '#f47230']
    for k in range(5):
        ax1.plot(x, [fl.Ein.mu(v)[k] for v in x], color=mf_cols[k])
        ax1.text([-1.08, -0.78, 0, 0.78, 1.08][k], 1.06, LABELS[k], ha='center', fontsize=plt.rcParams['font.size']*0.85, color=mf_cols[k])
    ax1.set_title('Inputs $e_n$, $\\Delta e_n$', fontsize=plt.rcParams['font.size']); ax1.set_ylim(0, 1.24); ax1.set_xlabel('normalised universe'); ax1.set_ylabel('membership')
    y = np.linspace(-1.5, 1.5, 601)
    for k in range(5):
        ax2.plot(y, Uout_mf(fl.U, k, y), color=mf_cols[k])
        ax2.text([-1.0, -0.32, 0, 0.32, 1.0][k], [1.06, 1.06, 1.12, 1.06, 1.06][k], LABELS[k], ha='center', fontsize=plt.rcParams['font.size']*0.85, color=mf_cols[k])
    ax2.set_xlim(-1.5, 1.5); ax2.set_ylim(0, 1.24); ax2.set_title('Output $\\Delta u_n$', fontsize=plt.rcParams['font.size']); ax2.set_xlabel('normalised universe')
    for a in (ax1, ax2): style(a)
    g = fl.grid[::5]; E, DE = np.meshgrid(g, g); Z = fl.lut[::5, ::5]
    ax3.plot_surface(E, DE, Z, cmap='Blues', edgecolor='none', alpha=0.95, rstride=1, cstride=1)
    ax3.set_xlabel('$e_n$', labelpad=-6); ax3.set_ylabel('$\\Delta e_n$', labelpad=-6); ax3.set_zlabel('$\\Delta u_n$', labelpad=-6)
    ax3.tick_params(pad=-3); ax3.view_init(28, -125); ax3.set_title('Control surface (Mamdani, centroid)', fontsize=plt.rcParams['font.size'])
    fig.subplots_adjust(wspace=0.35)
    save(fig, 'fig_flc')

# ---------- Fig: NARX identification ----------
def narx_fig():
    hor = np.load('../data/narx_hor_r3.npy'); V = np.load('../data/narx_valid.npy', allow_pickle=True).item()
    from nnlib import MLP
    from narx2 import rollout
    fig, axs = plt.subplots(1, 2, figsize=(W2, 1.9) if MODE == 'paper' else (W2, 4.0), gridspec_kw=dict(width_ratios=[1, 2.2], wspace=0.22))
    h = np.arange(1, 26)*0.1
    ax = axs[0]; style(ax)
    ax.plot(h, hor[0], color='#9a9a9a', marker='o', ms=2.5, label='series-parallel (1-step LM)')
    ax.plot(h, hor[1], color='#257de0', marker='o', ms=2.5, label='+ parallel-mode LM (sensitivities)')
    ax.set_xlabel('prediction horizon (ms)'); ax.set_ylabel('RMSE of $\\hat v_o$ (V)'); ax.legend(frameon=False, loc='upper left')
    ax = axs[1]; style(ax); ep = V['ep']; t = np.arange(len(ep))*0.1
    ax.plot(t, ep[:, 0], color='#191919', lw=plt.rcParams['lines.linewidth']*0.9, label='switched converter (measured)')
    for tag, c, lab in [('par_r3', '#257de0', '25-step NARX predictions')]:
        m = MLP.load('../data/narx_%s.npz' % tag); n = 3
        for k0 in range(40, len(ep)-30, 35):
            W = ep[k0-n+1:k0+26][None]
            r = rollout(m, W, n, need_jac=False).reshape(25, 2, 1)
            vpred = r[:, 0, 0] + ep[k0+1:k0+26, 0]
            ax.plot(t[k0+1:k0+26], vpred, color=c, lw=plt.rcParams['lines.linewidth']*1.2, label=lab if k0 == 40 else None)
    ax.set_xlim(0, 60); ax.set_xlabel('time (ms)'); ax.set_ylabel('$v_o$ (V)'); ax.legend(frameon=False, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.0))
    save(fig, 'fig_narx')

# ---------- Fig: Bode validation ----------
def bode_fig():
    d = np.load('../data/freqresp.npy', allow_pickle=True).item()
    fig, axs = plt.subplots(2, 1, figsize=(W1, 2.4) if MODE == 'paper' else (W1, 5.2), sharex=True, gridspec_kw=dict(hspace=0.12))
    from design_pi import Gvi, Gci
    from plant import P
    for tag, c, lab in [('nom', '#257de0', 'nominal (24 V)'), ('worst', '#f47230', 'worst corner (18 V, L+30 %, C−30 %)')]:
        fs, H, G = d[tag]; ff = np.logspace(1, np.log10(2500), 300); s = 2j*np.pi*ff
        kw = dict(Vin=24.0) if tag == 'nom' else dict(Vin=18.0, Lf=1.3, Cf=0.7)
        Gm = Gci(s, Lf=kw.get('Lf', 1))*Gvi(s, kw['Vin'], P['Rn'], kw.get('Lf', 1), kw.get('Cf', 1))[0]
        axs[0].semilogx(ff, 20*np.log10(abs(Gm)), color=c, label='averaged model, ' + lab)
        axs[0].semilogx(fs, 20*np.log10(abs(H)), 'o', color=c, ms=3.5, mfc='white', mew=1.0)
        ph = np.unwrap(np.angle(Gm))*180/np.pi; phs = np.unwrap(np.angle(H))*180/np.pi
        axs[1].semilogx(ff, ph, color=c); axs[1].semilogx(fs, phs, 'o', color=c, ms=3.5, mfc='white', mew=1.0)
    axs[0].plot([], [], 'o', color='#4d4d4d', mfc='white', label='switched simulation (injected sine)')
    axs[0].set_ylabel('$|\\hat v_o/\\hat i_{ref}|$ (dB)'); axs[1].set_ylabel('phase (°)'); axs[1].set_xlabel('frequency (Hz)')
    axs[0].legend(frameon=False, fontsize=plt.rcParams['legend.fontsize']*0.95, loc='lower left')
    for a in axs: style(a)
    save(fig, 'fig_bode')

# ---------- Fig: Monte Carlo + Pareto ----------
def mc_fig():
    names = ['PI', 'PI-opt', 'FLC', 'NN-MPC', 'ANN']
    data = []
    for n in names:
        res = pickle.load(open('../data/mc_%s.pkl' % n, 'rb'))
        data.append(np.array([x['m1']['iae'] + x['m2']['iae'] for x in res]))
    par = pickle.load(open('../data/pareto.pkl', 'rb'))
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.1) if MODE == 'paper' else (W2, 4.4), gridspec_kw=dict(wspace=0.25))
    ax = axs[0]; style(ax)
    bp = ax.boxplot(data, orientation='horizontal', whis=(5, 95), widths=0.55, patch_artist=True, showfliers=True,
                    flierprops=dict(marker='o', ms=2, mfc='#999999', mec='none'), medianprops=dict(color='white', lw=1.5))
    for p, n in zip(bp['boxes'], names): p.set_facecolor(COL[n]); p.set_edgecolor(COL[n])
    for k, n in enumerate(names):
        for w in bp['whiskers'][2*k:2*k+2] + bp['caps'][2*k:2*k+2]: w.set_color(COL[n])
    ax.set_yticks(range(1, 6)); ax.set_yticklabels([LBL[n] for n in names]); ax.set_xscale('log')
    ax.set_xlabel('IAE per case (V·ms), log scale — 150 unseen random converters'); ax.invert_yaxis()
    for k, d in enumerate(data):
        ax.text(d.max()*1.15, k+1, 'median %.2f' % np.median(d), va='center', fontsize=plt.rcParams['font.size']*0.8, color='#333333')
    ax.set_xlim(0.2, 60)
    ax = axs[1]; style(ax)
    kaps = sorted(k for (n, k) in par if n == 'PI')
    xs = [par[('PI', k)][2] for k in kaps]; ys = [par[('PI', k)][0] for k in kaps]; y95 = [par[('PI', k)][1] for k in kaps]
    ax.plot(xs, ys, '-o', color='#4d4d4d', ms=3, label='PI gain sweep κ·(K$_p$,K$_i$): median')
    ax.plot(xs, y95, ':o', color='#4d4d4d', ms=2.5, mfc='white', label='PI gain sweep: 95th pct.')
    for k, x, y in zip(kaps, xs, ys):
        if k in (0.5, 1.0, 2.0, 5.0): ax.annotate('κ=%g' % k, (x, y), textcoords='offset points', xytext=(3, -8), fontsize=plt.rcParams['font.size']*0.75, color='#4d4d4d')
    for n in ['PI-opt', 'FLC', 'NN-MPC', 'ANN']:
        v = par[(n, 1)]
        ax.plot(v[2], v[0], 'o', color=COL[n], ms=6); ax.plot(v[2], v[1], 'o', color=COL[n], ms=5, mfc='white', mew=1.2)
        ax.plot([v[2], v[2]], [v[0], v[1]], color=COL[n], lw=0.8)
        off = {'PI-opt': (-58, -3), 'FLC': (6, 8), 'NN-MPC': (5, 2), 'ANN': (-52, -3)}[n]
        ax.annotate(LBL[n], (v[2], v[0]), textcoords='offset points', xytext=off, fontsize=plt.rcParams['font.size']*0.8, color='#191919')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('noise sensitivity: RMS of $i_{ref}$ jitter (A)'); ax.set_ylabel('IAE (V·ms)')
    ax.legend(frameon=False, loc='upper right', fontsize=plt.rcParams['legend.fontsize']*0.9)
    save(fig, 'fig_mc')

# ---------- Fig (slides): switched waveform ----------
def wave_fig():
    from plant import run_waveform, P
    x = np.array([8.7, 48.2])
    t, i, v = run_waveform(x, 0.519, 24.0, P['Rn'], P['L'], P['C'], P['rL'], P['rC'], P['Ron'], P['VF'], P['rD'], P['Ts'], 60, 40)
    t, i, v = run_waveform(x, 0.519, 24.0, P['Rn'], P['L'], P['C'], P['rL'], P['rC'], P['Ron'], P['VF'], P['rD'], P['Ts'], 4, 60)
    fig, axs = plt.subplots(2, 1, figsize=(W1, 2.6) if MODE == 'paper' else (W1, 4.6), sharex=True)
    axs[0].plot(t*1e6, i, color='#257de0'); axs[0].set_ylabel('$i_L$ (A)')
    axs[1].plot(t*1e6, v, color='#f47230'); axs[1].set_ylabel('$v_o$ (V)'); axs[1].set_xlabel('time (µs)')
    for k in range(5): 
        for a in axs: a.axvline(k*20, color='#bbbbbb', lw=0.6, ls=':')
    for a in axs: style(a)
    save(fig, 'fig_wave')

for f in (transients, flc_fig, narx_fig, bode_fig, mc_fig, wave_fig):
    try: f(); print('ok', f.__name__)
    except Exception as e: import traceback; traceback.print_exc()
