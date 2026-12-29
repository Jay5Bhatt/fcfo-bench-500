# schedule-se-2026 (MIT)

Standalone, zero-dependency Python calculator for 2026 US self-employment tax using the public IRS Schedule SE (Form 1040) formula and the 2026 Social Security wage base (`$184,500`).

## Public sources

- 2026 OASDI taxable maximum (`$184,500`): https://www.ssa.gov/oact/cola/cbb.html
- IRS Schedule SE (Form 1040) instructions (`92.35%` factor, `12.4%` Social Security, `2.9%` Medicare, `$400` threshold, `50%` deductible half): https://www.irs.gov/forms-pubs/about-schedule-se-form-1040

## Usage

```python
from packages.schedule_se_2026 import compute_schedule_se

res = compute_schedule_se(net_profit=250_000.0, w2_ss_wages=0.0, year=2026)
print(res.se_taxable_earnings)   # 230875.0
print(res.social_security_tax)   # 22878.0
print(res.medicare_tax)          # 6695.38
print(res.total_se_tax)          # 29573.38
print(res.deductible_half)       # 14786.69
```

## Scope and limits

- Covers 2026 IRS Schedule SE (Form 1040) self-employment tax only (Social Security 12.4% up to the $184,500 wage base plus Medicare 2.9%).
- Does NOT compute Additional Medicare Tax (Form 8959, 0.9% over filing-status thresholds), federal income tax, state tax, or QBI deduction.
- Not tax advice. Built from public IRS/SSA publications, independent of any private application code.
