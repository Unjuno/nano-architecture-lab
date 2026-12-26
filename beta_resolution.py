"""Refine the two-block grid analytically without fitting simulation samples."""
import csv
import sys

from beta_schedule import best_blocks


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['length', 'spacing', 'early', 'late', 'risk', 'feasible'])
    for length in (7, 15):
        for step in (50, 10, 5, 1):
            rates, mean, feasible = best_blocks(length, step)
            writer.writerow([length, step / 1000, rates[0], rates[-2], mean, feasible])
