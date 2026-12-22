#!/usr/bin/env bash
# Download the seven benchmark CSV files into ./datasets with the expected layout:
#   datasets/ETT-small/{ETTh1,ETTh2,ETTm1,ETTm2}.csv
#   datasets/electricity/electricity.csv
#   datasets/exchange_rate/exchange_rate.csv
#   datasets/weather/weather.csv
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
BASE="https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main"
mkdir -p datasets/ETT-small datasets/electricity datasets/exchange_rate datasets/weather
for f in ETTh1 ETTh2 ETTm1 ETTm2; do
  [ -f "datasets/ETT-small/$f.csv" ] || curl -fL "$BASE/ETT-small/$f.csv" -o "datasets/ETT-small/$f.csv"
done
[ -f datasets/electricity/electricity.csv ] || curl -fL "$BASE/electricity/electricity.csv" -o datasets/electricity/electricity.csv
[ -f datasets/exchange_rate/exchange_rate.csv ] || curl -fL "$BASE/exchange_rate/exchange_rate.csv" -o datasets/exchange_rate/exchange_rate.csv
[ -f datasets/weather/weather.csv ] || curl -fL "$BASE/weather/weather.csv" -o datasets/weather/weather.csv
echo "Datasets are in ./datasets"
