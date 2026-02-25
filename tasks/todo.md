# Plan
- [ ] Identify the 4 xfailed tests and confirm if they should be fixed or remain expected.
- [ ] Implement fixes for any xfailed tests that represent real defects.
- [ ] Re-run tests in `risk-calculator` conda environment.

# Review
- [x] Xfail items fixed; full suite: `conda run -n risk-calculator pytest -q 6.0/tests` -> 103 passed.
