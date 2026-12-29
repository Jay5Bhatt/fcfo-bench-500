"""
schedule_se_2026 (MIT License)
Standalone deterministic 2026 US Schedule SE (Form 1040) calculator written strictly
from public IRS Schedule SE (Form 1040) instructions and the 2026 SSA Contribution and
Benefit Base ($184,500). Contains zero proprietary application code.

Sources:
  - SSA 2026 Wage Base ($184,500): https://www.ssa.gov/oact/cola/cbb.html
  - IRS Schedule SE (Form 1040):   https://www.irs.gov/forms-pubs/about-schedule-se-form-1040
  - IRC 1401, 1402(a)(12), 1402(b)(2), 164(f)
"""
from dataclasses import dataclass

SE_NET_EARNINGS_FACTOR = 0.9235       # Schedule SE Line 4a (1 - 0.0765)
SE_MINIMUM_THRESHOLD = 400.0          # Schedule SE Line 4c / IRC 1402(b)(2)
SOCIAL_SECURITY_RATE = 0.124          # Schedule SE Line 10 (12.4%)
MEDICARE_RATE = 0.029                 # Schedule SE Line 11 (2.9%)
SSA_WAGE_BASE_BY_YEAR = {
    2024: 168_600.0,
    2025: 176_100.0,
    2026: 184_500.0,
}


@dataclass(frozen=True)
class ScheduleSEResult:
    year: int
    net_profit: float
    w2_ss_wages: float
    se_taxable_earnings: float        # Line 4a / 4c
    remaining_ss_cap: float           # Line 9
    social_security_tax: float        # Line 10
    medicare_tax: float               # Line 11
    total_se_tax: float               # Line 12
    deductible_half: float            # Line 13 (Schedule 1)


def compute_schedule_se(net_profit: float, w2_ss_wages: float = 0.0, year: int = 2026) -> ScheduleSEResult:
    """Compute US Schedule SE (Form 1040) self-employment tax from public IRS lines."""
    if year not in SSA_WAGE_BASE_BY_YEAR:
        raise ValueError(f"Unsupported tax year {year}; supported: {sorted(SSA_WAGE_BASE_BY_YEAR)}")
    profit = max(0.0, float(net_profit))
    w2 = max(0.0, float(w2_ss_wages))
    se_base = profit * SE_NET_EARNINGS_FACTOR
    if se_base < SE_MINIMUM_THRESHOLD:
        return ScheduleSEResult(year, profit, w2, round(se_base, 2), max(0.0, SSA_WAGE_BASE_BY_YEAR[year] - w2), 0.0, 0.0, 0.0, 0.0)
    remaining_cap = max(0.0, SSA_WAGE_BASE_BY_YEAR[year] - w2)
    ss_tax = min(se_base, remaining_cap) * SOCIAL_SECURITY_RATE
    med_tax = se_base * MEDICARE_RATE
    total = ss_tax + med_tax
    return ScheduleSEResult(
        year=year,
        net_profit=profit,
        w2_ss_wages=w2,
        se_taxable_earnings=round(se_base, 2),
        remaining_ss_cap=round(remaining_cap, 2),
        social_security_tax=round(ss_tax, 2),
        medicare_tax=round(med_tax, 2),
        total_se_tax=round(total, 2),
        deductible_half=round(total / 2.0, 2),
    )
