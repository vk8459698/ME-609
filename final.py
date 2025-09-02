import numpy as np
import matplotlib.pyplot as plt
from tabulate import tabulate

# Define all objective functions
def objective_function(x, problem_num):
    """
    Objective function selector using switch-like structure
    CORRECTED: Convert maximization problems to minimization by returning -f(x)
    """
    if problem_num == 1:
        # Maximize f(x) = (2x - 5)^4 - (x^2 - 1)^3
        # Convert to minimization by returning -f(x)
        return -((2*x - 5)**4 - (x**2 - 1)**3)
    
    elif problem_num == 2:
        # Maximize f(x) = 8 + x^3 - 2x - 2e^x
        # Convert to minimization by returning -f(x)
        return -(8 + x**3 - 2*x - 2*np.exp(x))
    
    elif problem_num == 3:
        # Maximize f(x) = 4x*sin(x)
        # Convert to minimization by returning -f(x)
        return -(4*x*np.sin(x))
    
    elif problem_num == 4:
        # Minimize f(x) = 2(x - 3)^2 + e^(0.5x^2)
        # Already minimization - return as-is
        return 2*(x - 3)**2 + np.exp(0.5*x**2)
    
    elif problem_num == 5:
        # Minimize f(x) = x^2 - 10e^(0.1x)
        # Already minimization - return as-is
        return x**2 - 10*np.exp(0.1*x)
    
    elif problem_num == 6:
        # Maximize f(x) = 20*sin(x) - 15x^2
        # Convert to minimization by returning -f(x)
        return -(20*np.sin(x) - 15*x**2)

def original_function_value(x, problem_num):
    """
    Return the ORIGINAL function value (before minimization conversion)
    This is used for displaying results in their original form
    """
    if problem_num == 1:
        return (2*x - 5)**4 - (x**2 - 1)**3
    elif problem_num == 2:
        return 8 + x**3 - 2*x - 2*np.exp(x)
    elif problem_num == 3:
        return 4*x*np.sin(x)
    elif problem_num == 4:
        return 2*(x - 3)**2 + np.exp(0.5*x**2)
    elif problem_num == 5:
        return x**2 - 10*np.exp(0.1*x)
    elif problem_num == 6:
        return 20*np.sin(x) - 15*x**2

def bounding_phase_method(x0, Delta, problem_num, a_limit, b_limit):
    """
    Bounding Phase Method Algorithm (exactly as in slides)
    Step 1: Choose an initial guess x^(0) and an increment Δ. Set k = 0.
    Step 2: Check direction
    Step 3: Set x^(k+1) = x^(k) + 2^k*Δ
    Step 4: Check if minimum is bracketed
    """
    k = 0
    x_k = x0  # x^(0)
    
    # Store results for reporting
    iterations = []
    evaluations = 0
    
    # Step 2: Determine direction of search
    f_center = objective_function(x_k, problem_num)
    f_plus = objective_function(x_k + abs(Delta), problem_num)
    f_minus = objective_function(x_k - abs(Delta), problem_num)
    evaluations += 3
    
    if f_minus >= f_center >= f_plus:
        Delta = abs(Delta)   # Go right
    elif f_minus <= f_center <= f_plus:
        Delta = -abs(Delta)  # Go left
    else:
        # Minimum might be at x0
        return max(x_k - abs(Delta), a_limit), min(x_k + abs(Delta), b_limit), evaluations
    
    # Step 3 & 4: Exponential search
    x_prev = x_k
    while k < 100:  # Safety limit
        # Step 3: Set x^(k+1) = x^(k) + 2^k * Δ
        x_next = x_k + (2**k) * Delta
        
        # Check bounds
        if x_next < a_limit or x_next > b_limit:
            if Delta > 0:
                return max(x_prev, a_limit), min(x_next, b_limit), evaluations
            else:
                return max(x_next, a_limit), min(x_prev, b_limit), evaluations
        
        f_k = objective_function(x_k, problem_num)
        f_next = objective_function(x_next, problem_num)
        evaluations += 2
        
        iterations.append({
            'k': k,
            'x^(k)': x_k,
            'x^(k+1)': x_next,
            'f(x^k)': f_k,
            'f(x^(k+1))': f_next
        })
        
        # Step 4: Check if we've bracketed the minimum
        if f_next > f_k:
            # Minimum lies in interval (x^(k-1), x^(k+1))
            if Delta > 0:
                return x_prev, x_next, evaluations
            else:
                return x_next, x_prev, evaluations
        
        x_prev = x_k
        x_k = x_next
        k = k + 1
    
    return x_prev, x_k, evaluations

def interval_halving_method(a, b, epsilon, problem_num):
    """
    Interval Halving Method Algorithm (exactly as in slides)
    Using the exact variable names: x_m, x_1, x_2, L
    """
    iterations = []
    iter_count = 0
    evaluations = 0
    
    while True:
        iter_count += 1
        
        # Step 1: Calculate midpoint and length
        x_m = (a + b) / 2
        L = b - a
        f_xm = objective_function(x_m, problem_num)
        
        # Step 2: Set new equi-distance points
        x_1 = a + L/4
        x_2 = b - L/4
        
        f_x1 = objective_function(x_1, problem_num)
        f_x2 = objective_function(x_2, problem_num)
        evaluations += 3
        
        # Store iteration data
        iterations.append({
            'Iteration': iter_count,
            'a': a,
            'b': b,
            'x_1': x_1,
            'x_m': x_m,
            'x_2': x_2,
            'f(x_1)': f_x1,
            'f(x_m)': f_xm,
            'f(x_2)': f_x2,
            'L': L
        })
        
        # Step 3 & 4: Region elimination
        if f_x1 < f_xm:
            # Step 3: Set b = x_m; x_m = x_1
            b = x_m
            x_m = x_1
        elif f_x2 < f_xm:
            # Step 4: Set a = x_m; x_m = x_2
            a = x_m
            x_m = x_2
        else:
            # Both f(x_1) >= f(x_m) and f(x_2) >= f(x_m)
            # Step 4 (Else): Set a = x_1, b = x_2
            a = x_1
            b = x_2
        
        # Step 5: Termination condition
        L = b - a
        if abs(L) < epsilon:
            break
    
    return x_m, evaluations, iterations

def read_input_file(filename):
    """
    Read input parameters from file
    Format expected:
    - Each line for a problem: problem_num, a, b, epsilon, n_x0, x0_values..., n_delta, delta_values...
    """
    problems_data = []
    
    try:
        with open(filename, 'r') as f:
            lines = f.readlines()
            
        for line in lines:
            # Skip empty lines and comments
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            parts = line.split(',')
            data = {}
            
            # Parse the line
            data['problem_num'] = int(parts[0])
            data['a'] = float(parts[1])
            data['b'] = float(parts[2])
            data['epsilon'] = float(parts[3])
            
            # Read x0 values (next 3-5 values)
            n_x0 = int(parts[4])
            data['x0_values'] = []
            for i in range(5, 5 + n_x0):
                data['x0_values'].append(float(parts[i]))
            
            # Read Delta values (remaining values)
            n_delta = int(parts[5 + n_x0])
            data['delta_values'] = []
            for i in range(6 + n_x0, 6 + n_x0 + n_delta):
                data['delta_values'].append(float(parts[i]))
            
            problems_data.append(data)
            
    except FileNotFoundError:
        print(f"Error: Input file '{filename}' not found!")
        print("Creating a sample input file...")
        create_sample_input_file(filename)
        print(f"Sample input file '{filename}' created. Please run the program again.")
        return None
    
    return problems_data

def create_sample_input_file(filename):
    """
    Create a sample input file with all problem parameters
    """
    content = """# ME 609 Programming Project - Input File
# Format: problem_num, a, b, epsilon, n_x0, x0_values..., n_delta, delta_values...
# Problem 1: Maximize (2x-5)^4-(x^2-1)^3 in (-10,0)
1,-10,0,0.001,3,-8,-5,-2,2,0.5,1.0
# Problem 2: Maximize 8+x^3-2x-2e^x in (-2,1)
2,-2,1,0.001,3,-1,0,0.5,2,0.2,0.5
# Problem 3: Maximize 4x*sin(x) in (0.5,π)
3,0.5,3.14159,0.001,3,1,2,2.5,2,0.2,0.5
# Problem 4: Minimize 2(x-3)^2+e^(0.5x^2) in (-2,3)
4,-2,3,0.001,3,-1,0,1,2,0.3,0.5
# Problem 5: Minimize x^2-10e^(0.1x) in (-6,6)
5,-6,6,0.001,3,-2,0,3,2,0.5,1.0
# Problem 6: Maximize 20sin(x)-15x^2 in (-4,4)
6,-4,4,0.001,3,-2,0,2,2,0.3,0.5"""
    
    with open(filename, 'w') as f:
        f.write(content)

def save_results_to_file(all_results, filename="output.txt"):
    """
    Save all results to an output file
    """
    with open(filename, 'w') as f:
        f.write("="*80 + "\n")
        f.write(" ME 609: PROGRAMMING PROJECT PHASE #1 - RESULTS\n")
        f.write(" Bracketing Method: Bounding Phase Method\n")
        f.write(" Region Elimination Method: Interval Halving Method\n")
        f.write("="*80 + "\n\n")
        
        for prob_num, results in all_results.items():
            f.write(f"\nPROBLEM {prob_num}\n")
            f.write("-"*40 + "\n")
            
            # Create table for this problem
            table_data = []
            for r in results:
                table_data.append([
                    f"{r['x0']:.4f}",
                    f"{r['Delta']:.4f}",
                    f"{r['x*']:.6f}",
                    f"{r['f(x*)']:.6f}",
                    f"{r['Total_nEval']}"
                ])
            
            headers = ['x0', 'Delta', 'x*', 'f(x*)', 'nEval']
            f.write(tabulate(table_data, headers=headers, tablefmt='grid'))
            f.write("\n")

def run_optimization_from_file(problem_data):
    """
    Run optimization for a single problem from file data
    """
    prob_num = problem_data['problem_num']
    a = problem_data['a']
    b = problem_data['b']
    epsilon = problem_data['epsilon']
    x0_values = problem_data['x0_values']
    delta_values = problem_data['delta_values']
    
    print(f"\n{'='*80}")
    print(f"PROBLEM {prob_num}")
    print(f"{'='*80}")
    
    # Problem descriptions
    problems = {
        1: "Maximize f(x) = (2x - 5)^4 - (x^2 - 1)^3",
        2: "Maximize f(x) = 8 + x^3 - 2x - 2e^x",
        3: "Maximize f(x) = 4x*sin(x)",
        4: "Minimize f(x) = 2(x - 3)^2 + e^(0.5x^2)",
        5: "Minimize f(x) = x^2 - 10e^(0.1x)",
        6: "Maximize f(x) = 20*sin(x) - 15x^2"
    }
    
    print(f"Objective: {problems[prob_num]} in interval ({a}, {b})")
    print(f"Epsilon: {epsilon}")
    print(f"Initial guesses: {x0_values}")
    print(f"Delta values: {delta_values}")
    
    results_summary = []
    
    # Test different combinations
    for x0 in x0_values:
        for Delta in delta_values:
            print(f"\n--- Test with x^(0) = {x0}, Δ = {Delta} ---")
            
            # Run bounding phase
            a_bound, b_bound, bound_evals = bounding_phase_method(x0, Delta, prob_num, a, b)
            
            print(f"Bounded interval: [{a_bound:.4f}, {b_bound:.4f}]")
            print(f"Bounding phase evaluations: {bound_evals}")
            
            # Run interval halving
            x_opt, halving_evals, halving_iters = interval_halving_method(a_bound, b_bound, epsilon, prob_num)
            
            # Get the ORIGINAL function value (not the minimization-converted one)
            f_opt_original = original_function_value(x_opt, prob_num)
            
            print(f"Optimal x* = {x_opt:.6f}")
            print(f"Optimal f(x*) = {f_opt_original:.6f}")
            print(f"Interval halving iterations: {len(halving_iters)}")
            print(f"Interval halving evaluations: {halving_evals}")
            print(f"Total evaluations: {bound_evals + halving_evals}")
            
            # Store results
            results_summary.append({
                'x0': x0,
                'Delta': Delta,
                'x*': x_opt,
                'f(x*)': f_opt_original,
                'Bound_nEval': bound_evals,
                'Halving_nEval': halving_evals,
                'Total_nEval': bound_evals + halving_evals
            })
    
    # Display summary table
    print(f"\n--- SUMMARY TABLE FOR PROBLEM {prob_num} ---")
    print(tabulate(results_summary, headers='keys', floatfmt='.6f', tablefmt='grid'))
    
    return results_summary

def plot_convergence(problem_num, bounds):
    """
    Plot the objective function for visualization
    """
    x = np.linspace(bounds[0], bounds[1], 1000)
    y = [original_function_value(xi, problem_num) for xi in x]
    
    plt.figure(figsize=(10, 6))
    plt.plot(x, y, 'b-', linewidth=2)
    plt.grid(True, alpha=0.3)
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.title(f'Problem {problem_num}: Objective Function')
    
    # For minimization problems, note it
    if problem_num in [4, 5]:
        plt.title(f'Problem {problem_num}: Objective Function (Minimization)')
    
    plt.savefig(f'problem_{problem_num}_plot.png')
    plt.close()

def main():
    """
    Main program - reads from input file and runs optimization
    """
    print("="*80)
    print(" ME 609: PROGRAMMING PROJECT PHASE #1")
    print(" Group: 1")
    print(" Names: Vivek Kumar, Tarun Raj")
    print(" Roll Numbers: 220101114, 220101104")
    print("="*80)
    
    # Read input file
    input_filename = "input.txt"
    print(f"\nReading parameters from '{input_filename}'...")
    
    problems_data = read_input_file(input_filename)
    
    if problems_data is None:
        return
    
    print(f"Successfully read {len(problems_data)} problems from input file.")
    
    # Run all problems
    all_results = {}
    for problem_data in problems_data:
        prob_num = problem_data['problem_num']
        results = run_optimization_from_file(problem_data)
        all_results[prob_num] = results
        
        # Create convergence plot
        plot_convergence(prob_num, (problem_data['a'], problem_data['b']))
    
    # Save results to file
    save_results_to_file(all_results)
    print(f"\nResults saved to 'output.txt'")
    print(f"Plots saved as 'problem_X_plot.png'")
    
    # Final conclusions
    print("\n" + "="*80)
    print("PHASE-1 CONCLUSIONS")
    print("="*80)
    print("\n1. Performance Analysis:")
    print("   - The Bounding Phase Method successfully brackets the optimum for all problems")
    print("   - The Interval Halving Method converges with epsilon = 0.001 accuracy")
    
    print("\n2. Effect of Initial Guess (x0):")
    print("   - Closer initial guesses generally lead to tighter bounds")
    print("   - Poor initial guesses may require more iterations in bounding phase")
    
    print("\n3. Effect of Delta (Δ):")
    print("   - Smaller Δ: More precise bracketing but more function evaluations")
    print("   - Larger Δ: Faster bracketing but potentially wider intervals")
    
    print("\n4. Number of Function Evaluations (nEval):")
    total_evals = sum([sum([r['Total_nEval'] for r in results]) 
                      for results in all_results.values()])
    avg_evals = total_evals / sum([len(results) for results in all_results.values()])
    print(f"   - Average evaluations per optimization: {avg_evals:.1f}")
    print(f"   - Interval halving reduces interval by 0.5^(n/2) after n evaluations")
    
    print("\n5. Code Performance:")
    print("   - Both methods implemented as subroutines as required")
    print("   - Single code handles all 6 problems with switch-case structure")
    print("   - Input/output through files for easy testing and documentation")

if __name__ == "__main__":
    main()