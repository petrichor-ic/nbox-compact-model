#!/bin/bash
set -u
cd "$(dirname "$0")/$1"
jobs=${2:-4}
mkdir -p raw csv
one() {
  spectre "$1.scs" -format nutascii -raw "raw/$1.raw" +log "raw/$1.log" > /dev/null 2>&1
  python3 ../raw_to_csv.py "raw/$1.raw" "csv/$1.csv"
}
export -f one
ls *.scs | sed 's/\.scs$//' | xargs -P "$jobs" -I{} bash -c 'one {}'
grep -L "completes with 0 errors" raw/*.log > failed.txt
echo "$(ls csv | wc -l) runs, $(wc -l < failed.txt) failed"
