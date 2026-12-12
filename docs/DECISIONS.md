# MortgageLens — Decision Log

Every significant decision Daniel approved (see `RULES.md` rule 0). Newest at the bottom. Code that implements a decision cites its ID, e.g. `# Decision D-003`.

Status: `Approved`, `Rejected`, `Superseded by D-xxx`.

| ID | Date | Area | Decision | Options considered | Why | Status |
|---|---|---|---|---|---|---|
| D-001 | 2026-12-12 | Project | Build MortgageLens on HMDA 2018–2025 public loan-level data | FixTime (NYC 311), GridCast (EIA), T-Late (MBTA), FlightRisk, ComplaintRadar | Clearest product to Daniel; 13.5M records in 2025, no API key; strong fit for finance roles | Approved |

## Template for a new entry

```
| D-0NN | YYYY-MM-DD | Data cleaning / Features / Modeling / Fairness / Product / Stack | <one sentence> | <A vs B vs C, with key numbers> | <reason Daniel gave> | Approved |
```

Add longer reasoning below the table under a `### D-0NN` heading when a row isn't enough.
