import numpy as np

class AMACO:
    """
    Adaptive Multimodal Continuous ACO Implementation

    Key Features Implemented:
    1. Niche-Based Approach (Crowding)
    2. Adaptive σ Calculation per Niche
    3. DE Mutation Operator for Base Vector Construction
    4. Local Search around Seeds
    5. Random-based Niche Sizing

    """

    def __init__(self, func, dim, bounds, numAnts=50, maxIter=50, 
                 nicheSizes=[2,4,8,12], localSearchDeviation=1e-4, 
                 localSearchPoints=2):
        """
        Parameters
        ----------
        func : callable
            Fitness function to optimize (maximization).
        dim : int
            Dimensionality of the search space.
        bounds : tuple (low, high)
            Bounds for the search space.
        numAnts : int
            Population size (number of ants).
        maxIter : int
            Maximum number of iterations.
        nicheSizes : list of int
            Candidate niche sizes to choose from randomly each iteration.
        localSearchDeviation : float
            Standard deviation used in Gaussian local search.
        localSearchPoints : int
            Number of local search samples per seed.
        """
        self.func = func
        self.dim = dim
        self.bounds = bounds
        self.numAnts = numAnts
        self.maxIter = maxIter
        self.nicheSizes = nicheSizes
        self.localSearchDeviation = localSearchDeviation
        self.localSearchPoints = localSearchPoints

        self.lb, self.ub = bounds
        self.archiveSize = self.numAnts  # Archive same as colony size
        # Initialize archive of solutions
        self.archive = self.initPop(self.archiveSize)
        self.archive_fitness = self.fitnessEval(self.archive)

        # Parameters for AM-ACO
        # Each iteration, we form niches
        # Sigma, DE operator, local search implemented

    def initPop(self, size):
        return np.random.uniform(low=self.lb, high=self.ub, size=(size, self.dim))

    def fitnessEval(self, positions):
        return np.array([self.func(x) for x in positions], dtype=float)

    def clusterCrowding(self, pop, pop_fits, niche_size):
        """
        Clustering-based crowding niching as per [36] in the references.
        Sort solutions by fitness and group into clusters of niche_size.
        If the population size is not divisible by niche_size, last cluster has fewer.
        """
        sortedIndex = np.argsort(-pop_fits)  # descending order
        sortedPopped = pop[sortedIndex]
        sortedFits = pop_fits[sortedIndex]

        niches = []
        start = 0
        while start < len(sortedPopped):
            end = min(start+niche_size, len(sortedPopped))
            niches.append((sortedPopped[start:end], sortedFits[start:end]))
            start = end
        return niches

    def adaptSig(self, niche_fits, global_max, global_min):
        """
        Adaptive parameter adjusting strategy for sigma:
        σ_i = 0.1 + 0.3 * exp(- (FSi_max - FSi_min) / (FSmax - FSmin + η))
        """
        niche_max = np.max(niche_fits)
        niche_min = np.min(niche_fits)
        if abs(global_max - global_min) < 1e-14:
            diff_ratio = 0
        else:
            diff_ratio = ( (niche_max - niche_min) / (global_max - global_min + 1e-14) )
        sigma = 0.1 + 0.3 * np.exp(-diff_ratio)
        return sigma

    def constructSol(self, niche_solutions, niche_fits, sigma):
        """
        Construct new solutions for a niche using AM-ACO mechanism:
        1. Compute weights for solutions in the niche
        2. Roulette wheel selection to pick solution as base
        3. With 50% chance, apply DE operator using the seed solution
        4. Gaussian sampling around chosen base (or DE-shifted base)
        """
        ns = len(niche_solutions)
        # Compute weights
        rankIndex = np.argsort(-niche_fits)
        w = np.zeros(ns)
        for i, idx in enumerate(rankIndex):
            # According to ACOR: w_j = exp(- (rank(j)-1)^2 / (2 σ^2 N^2)) / (σ N sqrt(2π))
            # Simplify using given formula: wj = (1/(σNP√2π)) * exp(-(rank(j)-1)^2/(2σ^2NP^2))
            # rank(j) = i+1
            w[i] = np.exp(-((i)**2)/(2*(sigma**2)*ns**2))
        w /= np.sum(w)

        # Build new niche solutions
        newSol = []
        # Seed (best in niche)
        seedIndex = np.argmax(niche_fits)
        seed = niche_solutions[seedIndex]

        for _ in range(ns):
            # Roulette wheel selection
            r = np.random.rand()
            cum = np.cumsum(w)
            selected_idx = np.where(cum >= r)[0][0]
            selected_sol = niche_solutions[rankIndex[selected_idx]]

            # Random ξ in (0,1]
            xi = np.random.rand()
            # δ for Gaussian sampling
            delta = xi * np.mean(np.abs(niche_solutions - selected_sol), axis=0)
            # Construct base vector
            if np.random.rand() < 0.5:
                # No DE operator
                base = selected_sol
            else:
                # DE operator: μ = x_j + F(x_seed - x_j) with F random in (0,1]
                F = np.random.rand()
                base = selected_sol + F*(seed - selected_sol)

            # Gaussian sampling
            new_sol = np.zeros_like(base)
            for d in range(self.dim):
                std = np.mean(np.abs(niche_solutions[:,d] - selected_sol[d]))
                if std < 1e-14: 
                    std = (self.ub - self.lb)/10.0
                new_sol[d] = np.random.normal(loc=base[d], scale=std)
            
            # Clip to bounds
            new_sol = np.clip(new_sol, self.lb, self.ub)
            newSol.append(new_sol)
        return np.array(newSol), seed, seedIndex

    def local_search(self, seeds, seeds_fits):
        """
        Local search around seeds using Gaussian distribution:
        Probability of local search for seed i: P[i] = (FSE[i] + |FSEmin| + η)/(FSEmax + |FSEmin| + η)
        Sample N points and greedily replace the seed if better.
        """
        FSmax = np.max(seeds_fits)
        FSmin = np.min(seeds_fits)
        flag = (FSmin <= 0)
        if flag:
            norm_factor = (FSmax + abs(FSmin) + 1e-14)
        else:
            norm_factor = FSmax + 1e-14

        new_seeds = seeds.copy()
        new_seeds_fits = seeds_fits.copy()

        for i in range(len(seeds)):
            if flag:
                prob = (new_seeds_fits[i] + abs(FSmin) + 1e-14)/norm_factor
            else:
                prob = new_seeds_fits[i]/norm_factor
            if np.random.rand() <= prob:
                # Perform local search
                current_seed = new_seeds[i]
                current_fit = new_seeds_fits[i]
                for _ in range(self.localSearchPoints):
                    ls_candidate = current_seed + np.random.normal(0, self.localSearchDeviation, size=self.dim)
                    ls_candidate = np.clip(ls_candidate, self.lb, self.ub)
                    c_fit = self.func(ls_candidate)
                    if c_fit > current_fit:
                        current_seed = ls_candidate
                        current_fit = c_fit
                new_seeds[i] = current_seed
                new_seeds_fits[i] = current_fit

        return new_seeds, new_seeds_fits

    def run(self):
        best_fitness = np.max(self.archive_fitness)
        best_pos = self.archive[np.argmax(self.archive_fitness)]
        history = []

        for iteration in range(self.maxIter):
            # Randomly select niche size
            NS = np.random.choice(self.nicheSizes)
            # Form niches
            niches = self.clusterCrowding(self.archive, self.archive_fitness, NS)

            FSmax = np.max(self.archive_fitness)
            FSmin = np.min(self.archive_fitness)

            # Construct new population from niches
            new_pop = []
            seeds = []
            seeds_fits = []
            for niche_solutions, niche_fits in niches:
                sigma = self.adaptSig(niche_fits, FSmax, FSmin)
                generated, seed, seedIndex = self.constructSol(niche_solutions, niche_fits, sigma)
                new_pop.append(generated)
                seeds.append(seed)

            new_pop = np.vstack(new_pop)
            # Evaluate fitness of new population
            new_fits = self.fitnessEval(new_pop)

            # Update seeds (for local search)
            seeds = np.array(seeds)
            seed_fits = self.fitnessEval(seeds)
            # Local search
            seeds, seed_fits = self.local_search(seeds, seed_fits)

            # Merge seeds back into population if improved
            # For simplicity, just add seeds to population and select top NP solutions
            merged_pop = np.vstack([new_pop, seeds])
            merged_fits = np.concatenate([new_fits, seed_fits])

            # Select top archiveSize solutions
            top_idx = np.argsort(-merged_fits)[:self.archiveSize]
            self.archive = merged_pop[top_idx]
            self.archive_fitness = merged_fits[top_idx]

            # Track best solution
            curr_best_idx = np.argmax(self.archive_fitness)
            if self.archive_fitness[curr_best_idx] > best_fitness:
                best_fitness = self.archive_fitness[curr_best_idx]
                best_pos = self.archive[curr_best_idx]

            history.append(best_fitness)
            print(f"Iteration {iteration+1}/{self.maxIter}: Best Fitness = {best_fitness}")

        return best_pos, best_fitness, history
