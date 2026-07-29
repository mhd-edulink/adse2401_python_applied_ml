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

    p_value = 2.0 * (1.0 - normal_cdf(t_statistic))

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
        mean(b.energy for b in machine_a) - mean(b.energy for b in machine_b)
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
# -----------------------------------------------------------------------------
# n. Main execution function
# -----------------------------------------------------------------------------
def main() -> None:
    random_generator = Random(42)
    sample_size = 3000

    machine_a = generate_machine_a(random_generator, sample_size)
    machine_b = generate_machine_b(random_generator, sample_size)

    production_a = [b.production_time for b in machine_a]
    production_b = [b.production_time for b in machine_b]

    energy_a = [b.energy for b in machine_a]
    energy_b = [b.energy for b in machine_b]

    defect_a = [int(b.defective) for b in machine_a]
    defect_b = [int(b.defective) for b in machine_b]

    print("\nBicycle Manufacturing A/B Test")
    print("-" * 50)

    print(f"Machine A sample size: {len(machine_a)}")
    print(f"Machine B sample size: {len(machine_b)}")

    print("\nAverage Production Time")
    print("-" * 50)

    print(f"Machine A: {mean(production_a):.2f} minutes")
    print(f"Machine B: {mean(production_b):.2f} minutes")

    t_stat, p_value = welch_t_test(production_a, production_b)

    ci = confidence_interval(production_b)

    print(f"T statistic: {t_stat:.3f}")
    print(f"P-value: {p_value:.3f}")

    print(f"(5% confidence_interval) [{ci[0]:.2f}, {ci[1]:.2f}]")

    print("\nAverage energy consumption")
    print("-" * 50)

    print(f"Machine A: {mean(energy_a):.2f} kwh")
    print(f"Machine B: {mean(energy_a):.2f} kwh")

    t_stat, p_value = welch_t_test(energy_a, energy_b)
    ci = confidence_interval(energy_b)

    print(f"T statistic: {t_stat:.3f}")
    print(f"P-value: {p_value:.7f}")
    print(f"(95% confidence_interval) [{ci[0]:.2f}, {ci[1]:.2f}]")

    print("\nDefect Rate")
    print("-" * 50)
    print(f"Machine A: {defect_rates(machine_a):.2f}")
    print(f"Machine B: {defect_rates(machine_b):.2f}")

    t_stat, p_value = welch_t_test(defect_a, defect_b)

# ==============================================================================================
# 4. Run the script by invoking its main method
# ==============================================================================================
if __name__ == "__main__":
    main()