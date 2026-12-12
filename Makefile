.PHONY: check check-switch verify-switch bench-switch demo bench
check:
	python3 -m unittest discover -s tests -v
	python3 -m compileall -q arl benchmarks

check-switch:
	python3 -m unittest tests.test_switching -v

verify-switch:
	python3 -m benchmarks.switching all

bench-switch:
	python3 -m benchmarks.switching bench

demo:
	python3 -m arl.cli

bench:
	python3 -m benchmarks.run
