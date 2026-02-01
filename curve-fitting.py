"""
Problem 4: Curve Fitting with SciPy
You have data:
periods = [0.5, 1.2, 2.1, 3.0]   # years
distances = [0.63, 1.0, 1.6, 2.1]  # AU
Kepler’s 3rd law says:
𝑃^2 = 𝑎^3
Fit the data with SciPy’s curve_fit to check how well it matches.
Plot both data points and the fitted curve.

Usage examples:
    python curve-fitting.py
    python curve-fitting.py --save fit.png
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# Data
periods = np.array([0.5, 1.2, 2.1, 3.0])
distances = np.array([0.63, 1.0, 1.6, 2.1])


def kepler_law(a, k):
    """Kepler-like relation: period = k * a^(3/2)"""
    return k * a**1.5


def fit_and_plot(save_path: str | None = None):
    """Fit the model to data, print results, and either show or save the plot.

    Returns:
        (k_fit, k_err, residuals)
    """
    popt, pcov = curve_fit(kepler_law, distances, periods)
    k_fit = popt[0]
    k_err = np.sqrt(pcov[0, 0])

    fitted_periods = kepler_law(distances, k_fit)
    residuals = periods - fitted_periods

    print("given distances:", distances)
    print("given periods:", periods)
    print("fitted periods:", np.round(fitted_periods, 6))
    print("residuals are:", np.round(residuals, 6))
    print(f"Best fit k: {k_fit:.6f} ± {k_err:.6f}")

    # Plotting
    plt.figure(figsize=(8, 5))
    plt.scatter(distances, periods, color='red', label='Observed Data')

    a_smooth = np.linspace(0, distances.max() * 1.2, 200)
    plt.plot(a_smooth, kepler_law(a_smooth, k_fit), label=f'Fit: k={k_fit:.3f}', color='blue')

    # Shaded region for uncertainty
    plt.fill_between(a_smooth,
                     kepler_law(a_smooth, k_fit - k_err),
                     kepler_law(a_smooth, k_fit + k_err),
                     color='blue', alpha=0.2, label='1-sigma Uncertainty')

    plt.xlabel('Distance (AU)')
    plt.ylabel('Period (years)')
    plt.title("Kepler's 3rd Law Fit with Error Margin")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)

    if save_path:
        plt.savefig(save_path, dpi=200)
        print(f"Plot saved to: {save_path}")
        plt.close()
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit Kepler-like law to given data and plot results.")
    parser.add_argument("--save", help="Path to save the plot (PNG, PDF, etc.).")
    args = parser.parse_args()

    fit_and_plot(save_path=args.save)