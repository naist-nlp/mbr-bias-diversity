#!/bin/bash

wget -i url.txt -P ./data/

cd data

for file in *.tar.gz; do
    tar -xvzf "${file}"
done

cat 2017-da.csv \
    <(tail -n +2 2018-da.csv) \
    <(tail -n +2 2019-da.csv) \
    <(tail -n +2 2020-da.csv) \
> 1720-da.csv
