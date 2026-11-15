"""Check that every Table 3/4/5 row in the report matches the saved .npz traces.

For each run trained in this coursework, the epoch-100 values are rounded the way the
report rounds them (validation accuracy to 1 dp in %, cross-entropies to 3 dp) and the
script checks that some line of report/mlp-cw1-questions.tex contains them in order.

Usage (from the repository root):
    python scripts/check_report_numbers.py
"""
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'notebooks' / 'cw2_results'
TEX = (ROOT / 'report' / 'mlp-cw1-questions.tex').read_text(encoding='utf-8')

# Report label -> result file (one per training run carried out for this coursework).
RUNS = {
    'Table 3: dropout q=0.7': 't3_dropout_keep0.7.npz',
    'Table 3: L1 1e-3': 't3_l1_1e-3.npz',
    'Table 3: L2 1e-3': 't3_l2_1e-3.npz',
    'Table 3: label smoothing 0.1': 't3_label_smoothing0.1.npz',
    'Table 3: naive elastic net': 't3_elastic_net_l1_2e-05_l2_0.0005.npz',
    'Table 5: augmentation': 'q5_augment_rot10_shift2.npz',
}
for q in (0.7, 0.85, 0.97):
    for l2 in ('0.0005', '0.001', '0.005'):
        RUNS[f'Table 4: q={q}, l2={l2}'] = f't4_dropout{q}_l2_{l2}.npz'
RUNS['Table 4: q=0.97 + naive EN'] = 't4_dropout0.97_en_l1_2e-05_l2_0.0005.npz'

# Table rows with LaTeX markup removed, e.g. "\textbf{86.2}" -> "86.2".
rows = [re.sub(r'\\(textbf|emph)\{([^}]*)\}', r'\2', line) for line in TEX.splitlines() if '&' in line]

all_ok = True
for label, filename in RUNS.items():
    train_ce, valid_ce, _, valid_acc = np.load(RESULTS / filename)['stats'][-1]
    expected = [f'{100 * valid_acc:.1f}', f'{train_ce:.3f}', f'{valid_ce:.3f}']
    pattern = r'\D' + r'\D+'.join(re.escape(value) for value in expected) + r'(\D|$)'
    found = any(re.search(pattern, row) for row in rows)
    all_ok &= found
    print(f'{"OK  " if found else "MISS"} {label:<32} acc={expected[0]}  train CE={expected[1]}  '
          f'val CE={expected[2]}  gap={valid_ce - train_ce:.3f}')

test = np.load(RESULTS / 'q4_test_result.npz')
print(f'Q4 test evaluation of {test["model"]}: acc={100 * float(test["test_acc"]):.2f}%  '
      f'CE={float(test["test_ce"]):.3f}')
print('All table rows match the .npz traces.' if all_ok else 'Some rows do NOT match - check above.')
