"""Step 4 (no root): tables and plots for the report."""
import pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
d = pd.read_csv('results/summary.csv')
g = d.groupby('policy').agg(['mean', 'std']).round(3)
g.to_csv('results/summary_table.csv'); print(g.to_string())
for col, title in [('congested_sec', 'Congested seconds (any link > 80%)'), ('loss', 'Packet loss (%)'),
                   ('rtt', 'Mean RTT (ms)'), ('thr', 'Mean throughput (Mbps)'), ('jitter', 'Jitter (ms)')]:
    m = d.groupby('policy')[col].agg(['mean', 'std'])
    ax = m['mean'].plot.bar(yerr=m['std'], capsize=4, title=title, rot=0); ax.set_ylabel(col)
    plt.tight_layout(); plt.savefig(f'results/{col}.png', dpi=150); plt.close()
print('saved plots in results/')
