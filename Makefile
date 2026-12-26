OMP_NUM_THREADS ?= 1
export OMP_NUM_THREADS
SEEDS = 0 1 2 3 4 5 6 7 8 9

test:
	python -m pytest -q

quick:
	python scripts/run.py pendulum 0 --quick
	python scripts/run.py cartpole 0 --quick

all:
	for t in pendulum cartpole; do for s in $(SEEDS); do python scripts/run.py $$t $$s || exit 1; done; done
	python scripts/analyze.py

analyze:
	python scripts/analyze.py
