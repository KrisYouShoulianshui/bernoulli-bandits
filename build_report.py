"""Render the four-page report from the published study snapshot (run after analyze.py)."""
import csv
from pathlib import Path
import os
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
from reportlab.lib.colors import HexColor

if 'BANDIT_FONTS' in os.environ:
    fonts = Path(os.environ['BANDIT_FONTS'])
else:
    import matplotlib
    fonts = Path(matplotlib.get_data_path())/'fonts/ttf'
for name, file in [('V','DejaVuSans'),('B','DejaVuSans-Bold')]:
    pdfmetrics.registerFont(TTFont(name, str(fonts/(file+'.ttf'))))
Path('report').mkdir(exist_ok=True)
c = Canvas('report/BanditStudy.pdf',pagesize=(612,792),invariant=1)
c.setTitle('When does UCB1 overtake fixed exploration?')
c.setAuthor('Bandit simulation project')
ink,teal,gray = '#132F46','#006D70','#466072'


def text(x,y,s,size=10,font='V',color=ink):
    assert x + pdfmetrics.stringWidth(s,font,size) < 600, s
    c.setFillColor(HexColor(color))
    c.setFont(font,size)
    c.drawString(x,y,s)


def start(n, tag, title):
    global y
    text(44,749,'BERNOULLI BANDITS     /     '+tag,9,'B',teal)
    text(505,749,'0%d   /   04'%n,9,'B',gray)
    text(44,704,title,19,'B')
    text(44,28,'Tianze You    /    Undergraduate simulation project                                      December 2026',8,'V',gray)
    y = 675


def para(s, size=10.4, font='V',color=ink):
    global y
    for line in simpleSplit(s,font,size,524):
        text(44,y,line,size,font,color)
        y -= size*1.43
    y -= 10


def head(s):
    global y
    y -= 4
    text(44,y,s,13,'B',teal)
    y -= 21


def table(headers,rows,offsets):
    global y
    for i,row in enumerate([headers]+rows):
        c.setFillColor(HexColor(ink if i==0 else ('#E9F4F3' if i%2 else '#F4F7F9')))
        c.rect(44,y-6,524,20,fill=1,stroke=0)
        for x,s in zip(offsets,row):
            text(52+x,y,s,9,'V' if i else 'B',ink if i else '#ffffff')
        y -= 20
    y -= 10


def chart(name,caption):
    global y
    c.drawImage('figures/'+name+'.png',44,y-187,524,201,preserveAspectRatio=True)
    y -= 201
    para(caption,8.6,'V',gray)


def end():
    print('bottom',y)
    assert y>30
    c.showPage()


with open('results/contrasts.csv') as f:
    rows = list(csv.DictReader(f))


def contrast(r):
    return [f"{float(r['mean']):+.3f}", f"{float(r['se']):.3f}",
            f"[{float(r['simultaneous_low']):+.2f}, {float(r['simultaneous_high']):+.2f}]"]


start(1,'DESIGN','When does UCB1 overtake fixed exploration?')
para('A finite-horizon comparison of three policies across six reward gaps',12,'B',teal)
para('With arm means (0.2, 0.5, 0.8), UCB1 incurred 3.89 more units of mean cumulative pseudo-regret than fixed ε-greedy at 1,000 rounds. By 5,000 rounds it incurred 92.15 fewer. At two much smaller gaps, the data could distinguish Thompson sampling from UCB1 but could not resolve its ranking against ε-greedy.')
head('What the simulation measures')
para('At each round a policy selects one of three arms and observes only its binary reward. The arm means are (0.8 − 2Δ, 0.8 − Δ, 0.8). Rewards are stationary Bernoulli draws. Let N1, N2 and N3 denote pull counts through T. The two outcomes are')
para('Cumulative pseudo-regret  R = Δ(2N1 + N2)       Best-arm rate  = N3 / T',11,'B',teal)
para('Pseudo-regret adds the expected reward forgone on each chosen arm. It excludes noise in the realized payout. The best-arm rate includes deliberate exploration. A miss on arm 1 costs twice as much as a miss on arm 2.')
head('Policies and experiments')
para('After one pull per arm, ε-greedy explores uniformly with probability 0.10 and otherwise selects a highest empirical mean. UCB1 starts identically and maximizes the mean plus sqrt(2 ln(t) / N) using prior pulls N [1]. Both break ties uniformly. Thompson sampling (TS) draws from independent Beta(1 + successes, 1 + failures) posteriors and picks the largest draw from round one [2].')
table(['Question','Varied','Held fixed'],[
['H1   Reversal','Six horizons, two policies','Δ = 0.30, ε = 0.10'],
['H2   Ranking','Six gaps, three policies','T = 1,000, ε = 0.10'],
['Sensitivity','Five ε values for greedy','T = 1,000, Δ = 0.30 or 0.02']],[0,134,328])
head('How uncertainty was handled')
para('The initial 20 seeds informed the predictions and were excluded. The plan (Git 405893d) fixed 400 fresh indices, 1000–1399. Each comparison subtracts outcomes within index and uses the sample SD of the differences divided by 20 as its standard error. The same index need not produce identical reward sequences across policies.')
para('Eight planned differences share approximate 95% simultaneous coverage via two-sided Bonferroni normal intervals (critical value 2.734). Ordinary error bars show pointwise 95% Monte Carlo intervals. The unit of replication is a seed, never a checkpoint.',9.6)
end()

start(2,'HORIZON','The ranking reverses by 5,000 rounds')
para('H1 predicted higher expected regret for UCB1 at 1,000 rounds and lower regret at one or more later checkpoints. All four adjusted intervals have the predicted signs.')
chart('horizon','Figure 1. Left, pointwise intervals at six checkpoints. Right, simultaneous intervals for the four planned differences. The vertical scale is linear near zero and logarithmic beyond ±10. Negative favors UCB1.')
table(['Rounds','UCB1 − greedy','Paired SE','Simultaneous interval'],
      [[format(int(r['T']),','),*contrast(r)] for r in rows[:4]],[0,93,224,333])
head('Why the horizon matters')
para('Even after learning the best arm, uniform exploration loses (0.60 + 0.30 + 0) / 3 = 0.30 per exploratory pull in expectation. With ε = 0.10, that component alone costs 0.03 per round after initialization. Over 49,997 such rounds it contributes about 1,500 units, close to the measured total of 1,505.60. UCB1 averaged 96.77 at the same endpoint.')
para('UCB1’s logarithmic expected-regret bound for fixed positive gaps [1] motivates the long-run comparison. The bound does not locate the reversal. Each seed produced one 50,000-round trajectory per policy. The six prefixes are correlated and the experiment cannot identify the exact first reversal or establish that it was unique.')
end()

start(3,'ARM GAPS','Small gaps leave the top two unresolved')
para('H2 predicted lower regret for ε-greedy than TS, and lower regret for TS than UCB1, at both Δ = 0.02 and 0.01. The data support only the second part at both gaps.')
chart('gap','Figure 2. Means and pointwise 95% intervals at 1,000 rounds. Gaps are ordered categories. The right panel counts best-arm pulls over the entire trajectory. Some intervals are narrower than the markers.')
table(['Gap','Difference','Estimate','SE','Simultaneous interval'],
      [[r['gap'],'Greedy − TS' if i%2==0 else 'TS − UCB1',*contrast(r)] for i,r in enumerate(rows[4:])],[0,58,190,283,340])
head('Why the sample winner changes')
para('At Δ = 0.02, TS averaged 13.32 against 13.81 for ε-greedy. At Δ = 0.01, ε-greedy averaged 8.20 against 8.38 for TS. Both greedy-minus-TS intervals include zero. The complete prediction is inconclusive under the planned rule. Neither equality nor a stable winner follows from these data.')
head('Why regret can fall as selection gets worse')
para('From Δ = 0.05 to 0.01, TS selected the best arm less often (72.7% to 42.1%), yet its regret fell from 17.35 to 8.38. The cost of either mistake fell fivefold. In fact R cannot exceed 2TΔ, only 20 at the smallest gap. Changing the means also changes Bernoulli variances, which limits any causal interpretation of the gap sweep.')
end()

start(4,'SENSITIVITY','Rare losses change the mean')
para('At Δ = 0.30, ε = 0.05 had the lowest observed mean regret among the five settings. At Δ = 0.02, the difference between ε = 0.10 and 0.30 was just 0.12 units.')
chart('sensitivity','Figure 3. Exploratory comparison with 400 runs per setting. Panels have different vertical ranges. Error bars are pointwise 95% intervals. The main comparisons retain ε = 0.10 throughout.')
head('A closer look at the right tail')
para('A post hoc check at Δ = 0.30 illustrates why a single trajectory can mislead. At ε = 0.01, median regret was only 4.80, yet 43 of 400 runs reached at least 150, lifting the mean to 39.33. At ε = 0.05, the median rose to 17.40 but just six runs reached 150 and the mean fell to 25.74. The cutoff is descriptive and was chosen after simulation.')
para('Infrequent exploration may leave an early error uncorrected. The endpoint counts cannot establish that mechanism. A follow-up could record the time spent exploiting a suboptimal arm and repeat the comparison across different best-arm means.')
head('Scope and reproducibility')
para('The design covers three stationary arms, fixed initialization and a limited grid. Normal intervals approximate simulation uncertainty, especially for skewed outcomes. The 49.6 million pulls yield 14,400 endpoint rows after reusing shared cells. See study.py, analyze.py and results/. Weeks 1–4 supplied the policies and hypotheses. AI assistance implemented and ran the extension, analyzed outputs and drafted this report.',9.4)
head('References')
para('[1] P. Auer, N. Cesa-Bianchi and P. Fischer (2002). Finite-Time Analysis of the Multiarmed Bandit Problem. Machine Learning 47, 235–256. doi:10.1023/A:1013689704352',8.8)
para('[2] D. Russo, B. Van Roy, A. Kazerouni, I. Osband and Z. Wen (2018). A Tutorial on Thompson Sampling. Foundations and Trends in Machine Learning 11(1), 1–96. doi:10.1561/2200000070',8.8)
end()
c.save()
