# Dataset Integrity and Leakage Audit

## Dataset summary

| Partition | Images |
|---|---:|
| Training | 17,510 |
| Validation | 3,747 |
| Testing | 3,743 |
| Total | 25,000 |

## Verification performed

- SHA-256 hashes recomputed.
- Exact duplicate groups identified.
- Train-validation exact-hash overlap: 0.
- Train-test exact-hash overlap: 0.
- Validation-test exact-hash overlap: 0.
- Fixed split manifest documented.

## Limitation

SHA-256 exact-duplicate separation does not establish
patient-level or source-parent independence.

Patient/source-parent provenance verification remains outstanding.
