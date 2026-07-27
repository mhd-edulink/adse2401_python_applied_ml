"""
Python script to demonstrate A/B Testing in Bicycle Manufacturing

This program demonstrates how A/B Testing can be used to compare two bicycle
manufacturing processes.

Machine A: represents the current production line

Machine B: represents the upgraded production line

For every bicycle produced we record:
    - Where it passed quality inspection.
    - Production time
    - Energy consumption (KWh)

The program performs simple statistical analysis and estimates the annual business
impact of adopting machine B.
"""

# ==============================================================================================
# 0. Import required packages
# ==============================================================================================
from __future__ import annotations
from dataclasses import dataclass
from math import erf, sqrt
from random import Random
from statistics import mean, variance

import warnings

warnings.filterwarnings("ignore")


# ==============================================================================================
# 1. Bicycle dataclass
# ==============================================================================================
@dataclass
class Bicycle:
    defective: bool
    production_time: float
    energy: float


# ==============================================================================================
# 2. Helper Functions
# ==============================================================================================
def normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def confidence_interval(sample: list[float], confidence: float = 0.95) -> tuple[float]:
    z = 1.96 if confidence == 0.95 else 1.9
    sample_mean = mean(sample)
    sample_variance = variance(sample)
    margin = z * sqrt(sample_variance / len(sample))

    return sample_mean - margin, sample_mean + margin


def welch_t_test(sample_a: list[float], sample_b: list[float]) -> tuple[float, float]:
    mean_a = mean(sample_a)
    mean_b = mean(sample_b)

    var_a = variance(sample_a)
    var_b = variance(sample_b)

    denominator = sqrt(
        (var_a / len(sample_a)) + (var_b / len(sample_b))
    )

    t_statistic = (mean_b - mean_a) / denominator

    p_value = 2.0(1.0 - normal_cdf(t_statistic))

    return t_statistic, p_value


def generate_machine_a(random_generator: Random, count: int) -> list[Bicycle]:
    bicycles = []
    for _ in range(count):
        defective = random_generator.random() < 0.05

        production_time = max(18.0, random_generator.gauss(45.0, 4.0))
        energy = random_generator.gauss(8.2, 0.55)

        bicycles.append(
            Bicycle(
                defective=defective,
                production_time=production_time,
                energy=energy,
            )
        )

    return bicycles


def generate_machine_b(random_generator: Random, count: int) -> list[Bicycle]:
    bicycles = []
    for _ in range(count):
        defective = random_generator.random() < 0.05

        production_time = max(18.0, random_generator.gauss(45.0, 4.0))
        energy = random_generator.gauss(8.2, 0.55)

        bicycles.append(
            Bicycle(
                defective=defective,
                production_time=production_time,
                energy=energy,
            )
        )

    return bicycles


def defect_rates(bicycles: list[Bicycle]) -> float:
    defective = sum(b.defective for b in bicycles)
    return defective / len(bicycles)


def estimate_annual_savings(
        machine_a: list[Bicycle], machine_b: list[Bicycle], annual_production: int
) -> None:

    average_time_saved = (
        mean(b.production_time for b in machine_b) - mean(b.production_time for b in machine_a)
    )
    average_energy_saved = (
        mean(b.energy for b in machine_a) - mean(b in energy for b in machine_b)
    )

    defects_avoided = (
        mean(b.energy for b in machine_a) - mean(b.energy for b in machine_b)
    )

    print("\nEstimated yearly impact")
    print("-" * 50)

    print(f"Production time saved: "
          f"\n{-average_time_saved * annual_production:,.0f} minutes"
          f"\nEnergy saved: "
          f"{average_energy_saved * annual_production:,.0f} kWh"
          f"\nDefective bicycles avoided: "
          f"\n{defects_avoided:,.0f} bicycles")

# ==============================================================================================
# 3. Main Execution Function
# ==============================================================================================

# ==============================================================================================
# 4. Run the script by invoking its main method
# ==============================================================================================
if __name__ == "__main__":
    main()