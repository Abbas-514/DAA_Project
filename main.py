import numpy as np
from AM_ACO import AMACO
import benchmarkFunctions as b
import matplotlib.pyplot as plt

# --- List of Functions and Configurations ---
functions = [
    (b.f1, 1, (0, 30)),  # (Function, Dimension, Bounds)
    (b.f2, 1, (0, 1)),
    (b.f3, 1, (0, 1)),
    (b.f4, 2, (-6, 6)),
    (b.f5, 2, (-5, 5)),
    (b.f6, 2, (-10, 10)),
    (b.f7, 2, (0.25, 10)),
    (b.f8, 2, (-1, 1)),
    (b.f9, 2, (-5, 5)),
    (b.f10, 2, (-5, 5)),
    (b.f11, 2, (-5, 5)),
    (b.f12, 2, (-5, 5))
]

# --- Run AM-ACO for All Functions ---
for idx, (func, dim, bounds) in enumerate(functions, start=1):
    print(f"Running F{idx}: {func.__name__}...")
    try:
        optimizer = AMACO(func=func, dim=dim, bounds=bounds, n_ants=50, max_iters=50)
        solution, fitness, history = optimizer.run()

        print(f"Best Solution for F{idx}: {solution}")
        print(f"Best Fitness for F{idx}: {fitness}\n")

        # Plot convergence history
        plt.figure()
        plt.plot(history)
        plt.xlabel("Iteration")
        plt.ylabel("Best Fitness")
        plt.title(f"AM-ACO Convergence for F{idx}")
        plt.savefig(f"F{idx}_convergence.png")  # Save plot for reference
        plt.close()

    except Exception as e:
        print(f"Error while running F{idx}: {e}\n")

print("Execution complete for all functions.")
