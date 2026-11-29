# Vibration Trend Classification and Onset Estimation — V2

[![make.fun](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

`main.py` (Python 3.13, stdlib only) reads one JSON line per case from
`MAKEFUN_INPUT_DIR` and writes `{"label", "onset_time"}` to
`MAKEFUN_OUTPUT_DIR`. Log-amplitude, rules-first classifier: inactive floor
readings are separated, rules A/B/C for `insufficient_data` are applied
literally, a flat/flat change-point split locates departures, and the label
is step / rise / spike from end level, post-onset level and peak.
