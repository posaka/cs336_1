python -m cProfile -o cprofile.prof .\draft.py
python -m pstats .\cprofile.prof
sort cumulative
stats 30
sort tottime
stats 30