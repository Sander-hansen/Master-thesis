from gurobipy import Model, GRB, quicksum
import gurobipy as gb
import random as r
import numpy as np



class StochasticFacilityLocationProblem:

    def __init__(self, n_customers: int, n_facilities: int, instance_no: int = 1,
                 D: float = 270,
                 fixed_cost_per_customer: float = 500,
                 capacity_per_customer: float = 15):
        '''
        Generates a random instance of the Facility Sizing Problem
        with stochastic demands, following the data-generation procedure of
        Laporte, Louveaux and Van Hamme (1994), Transportation Science 28(2).

        n_customers: number of customers (m in the paper)
        n_facilities: number of potential facility sites (n in the paper)
        instance_no: seed for the random number generator (default 1), so the
                     same instance can be regenerated. Change it to get a
                     different instance of the same size.
        R: net revenue per unit, assumed constant across all (i,j) as in the
           paper's control problems and Section 4 extension (default 400)
        D: multiplier on Euclidean distance for transportation costs, meant to
           represent the number of working days per year (default 270)
        fixed_cost_per_customer: fixed cost of opening a facility, scaled by m
                                  (f = fixed_cost_per_customer * m, default 500)
        capacity_per_customer: facility capacity, scaled by m
                                (C = capacity_per_customer * m, default 15)
        '''
        r.seed(instance_no)

        self.n_customers = n_customers
        self.n_facilities = n_facilities
        self.D = D

        # --- Customer locations: uniform on [0,100]^2 ---
        self.customer_coords = {j: (r.uniform(0, 100), r.uniform(0, 100))
                                 for j in range(n_customers)}

        # --- Demand distribution parameters (customer j's demand ~ Normal) ---
        # means mu_j ~ U[10,50], coefficients of variation sigma_j/mu_j ~ U[0.05,0.35]
        self.nu = {j: r.uniform(10, 50) for j in range(n_customers)}
        self.phi = {j: r.uniform(0.05, 0.35) for j in range(n_customers)}
        self.rho = {j: self.nu[j] * self.phi[j] for j in range(n_customers)}

        # --- Facility locations ---
        # 3 (or fewer) facilities placed in a 10x10 square centered on each of
        # the 3 customers with largest expected demand; the remaining n-3
        # facilities placed uniformly in the square (20,20)-(80,80).
        top_demand_customers = sorted(range(n_customers), key=lambda j: -self.nu[j])
        n_special = min(3, n_facilities)

        self.facility_coords = {}
        for idx in range(n_special):
            cx, cy = self.customer_coords[top_demand_customers[idx]]
            self.facility_coords[idx] = (cx + r.uniform(-5, 5),
                                          cy + r.uniform(-5, 5))
        for idx in range(n_special, n_facilities):
            self.facility_coords[idx] = (r.uniform(20, 80), r.uniform(20, 80))

        # --- Cost and capacity parameters ---
        self.C = {i: fixed_cost_per_customer * n_customers for i in range(n_facilities)}
        self.M = {i: capacity_per_customer * n_customers for i in range(n_facilities)}

        # transportation service operating cost c_ij = D * Euclidean distance(i,j)
        self.Q = {}
        for i in range(n_facilities):
            fx, fy = self.facility_coords[i]
            for j in range(n_customers):
                cx, cy = self.customer_coords[j]
                dist = np.sqrt((fx - cx) ** 2 + (fy - cy) ** 2)
                self.Q[i, j] = self.D * dist

    def generate_sample(self, sample_size: int, sample_no: int = 1):
        '''
        Generates an iid sample of customer demands from the underlying
        Normal(nu_j, rho_j^2) distributions.

        sample_size: number of samples
        sample_no: seed for the random number generator. Change this to
                   generate a different sample.

        Returns a dict {(j, s): demand} for j in range(n_customers),
        s in range(sample_size). Demands are clipped at 0, although with the
        chosen (nu, rho) ranges P(xi_j < 0) is negligible.
        '''
        np.random.seed(sample_no)
        demand = {(j, s): max(0.0, np.random.normal(self.nu[j], self.rho[j]))
                  for j in range(self.n_customers) for s in range(sample_size)}
        return demand




class FacilitySizingProblem:

    def __init__(self, data, demand:list, S:int = 1):
        '''
        Initializes the deterministic equivalent of the stochastic facility
        sizing problem (Section 3 of the paper).

        data: an instance of StochasticFacilityLocationProblem
        demand: a dict {(j, s): demand} for j in range(n_customers),
                s in range(sample_size), as returned by generate_sample()
        '''
        self.m = Model()
        self.data = data
        self.J = data.n_customers
        self.I = data.n_facilities
        self.S = S
        self.demand = demand

        # Variables
        self.x = self.m.addVars(self.I,name="x_i")
        self.y = self.m.addVars(self.I,self.J,self.S,name="y_ijs")
        
        # Objective
        self.m.setObjective(quicksum(data.C[i]*self.x[i] for i in range(self.I)) 
                            + (1/self.S)*quicksum(data.Q[i,j]*self.y[i,j,s] for i in range(self.I) for j in range(self.J) for s in range(self.S)), GRB.MINIMIZE)
        
        # Constraints
        self.m.addConstrs(self.x[i] <= data.M[i] for i in range(self.I))
        self.m.addConstrs(quicksum(self.y[i,j,s] for i in range(self.I)) >= self.demand[j,s] for j in range(self.J) for s in range(self.S))
        self.m.addConstrs(quicksum(self.y[i,j,s] for j in range(self.J)) <= self.x[i] for i in range(self.I) for s in range(self.S))

    def solve(self):
        self.m.Params.OutputFlag=0
        self.m.optimize()
        
    def get_objective(self):
        return self.m.objVal





class MasterProblem:

    def __init__(self,data, demand:list, S:int = 1):
        self.m = Model()
        self.data = data
        self.J = data.n_customers
        self.I = data.n_facilities
        self.S = S
        self.demand = demand


        # Variables
        self.x = self.m.addVars(self.I,name="x_i")
        self.y = self.m.addVars(self.I,self.J,self.S,name="y_ijs")
        self.eta = self.m.addVar(name='eta', lb=0)

        # Objective
        self.m.setObjective(quicksum(data.C[i]*self.x[i] for i in range(self.I)) + self.eta, GRB.MINIMIZE)

        # Constraints
        self.m.addConstrs(self.x[i] <= data.M[i] for i in range(self.I))

    def solve(self):
        self.m.Params.OutputFlag = 0
        self.m.optimize()
        if self.m.status != GRB.OPTIMAL and self.m.status != GRB.SUBOPTIMAL:
            print(f"MasterProblem model not solved successfully. Status: {self.m.status}")

    def print_solution(self):
        print("Objective : ",self.m.objVal)
        print("x : ", self.m.getAttr('x',self.x))
        print("eta : ", self.eta.x)

    def get_X(self):
        if self.m.status == GRB.OPTIMAL or self.m.status == GRB.SUBOPTIMAL:
            return self.m.getAttr('x', self.x)
        else:
            print(f"Cannot retrieve solution. Model status: {self.m.status}")
            return None

    def get_y(self):
        return self.m.getAttr('x',self.y)

    def get_eta(self):
        return self.eta.x

    def get_objective(self):
        return self.m.objVal

    def add_fc(self,s:int,sigma:list,pi:list):
        self.m.addConstr(quicksum(sigma[i]*self.x[i] for i in range(self.I)) + quicksum(pi[j] * self.demand[j,s] for j in range(self.J)) <= 0)
        
    #def add_fc(self, sigma_list: list, pi_list: list):
        #expr = (1 / self.S) * quicksum(
            #sigma_list[s][i] * self.x[i]
            #for i in range(self.I) for s in range(self.S)
        #) + (1 / self.S) * quicksum(
            #pi_list[s][j] * self.demand[j, s]
            #for j in range(self.J) for s in range(self.S)
        #)
        #self.m.addConstr(expr <= 0)

    def add_oc(self, alpha_list: list, beta_list: list):
        expr = (1 / self.S) * quicksum(
            beta_list[s][i] * self.x[i]
            for i in range(self.I) for s in range(self.S)
        ) + (1 / self.S) * quicksum(
            alpha_list[s][j] * self.demand[j, s]
            for j in range(self.J) for s in range(self.S)
        )
        self.m.addConstr(expr <= self.eta)




class FSP:

    def __init__(self,data,demand:list,s:int, X:list):
        self.m = Model()
        self.data = data
        self.J = data.n_customers
        self.I = data.n_facilities
        self.demand = demand

        # Variables
        self.wm = self.m.addVars(self.I,name="wm_i", lb=0)
        self.wp = self.m.addVars(self.J,name="wp_j", lb=0)
        self.y = self.m.addVars(self.I,self.J,name="y_ijs")

        # Objective
        self.m.setObjective(quicksum(self.wm[i] for i in range(self.I)) + quicksum(self.wp[j] for j in range(self.J)), GRB.MINIMIZE)
        #self.m.ModelSense = -1

        # Constraints
        self.c1 = self.m.addConstrs(quicksum(self.y[i,j] for i in range(self.I)) + self.wp[j] >= self.demand[j,s] for j in range(self.J))
        self.c2 = self.m.addConstrs(quicksum(self.y[i,j] for j in range(self.J)) - self.wm[i] <= X[i] for i in range(self.I))

    def solve(self):
        self.m.Params.OutputFlag=0
        self.m.optimize()

    def get_objective(self):
        if self.m.status == GRB.OPTIMAL or self.m.status == GRB.SUBOPTIMAL:
            return self.m.objVal
        else:
            print("FSP model status:", self.m.status)
            return None

    def get_dual(self):
        pi = {j: self.c1[j].Pi for j in range(self.J)}
        sigma = {i: self.c2[i].Pi for i in range(self.I)}
        return sigma, pi

    def print_solution(self):
        print("Objective : ",self.m.objVal)
        print("y : ", self.m.getAttr('x',self.y))
        print("Pi1 : ", self.c1.Pi)
        print("Pi2 : ", self.c2.Pi)




class OSP:

    def __init__(self,data,demand:int, s:int, X:float):
        self.m = Model()
        self.data = data
        self.J = data.n_customers
        self.I = data.n_facilities
        self.demand = demand

        # Variables
        self.y = self.m.addVars(self.I,self.J,name="y_ijs")

        # Objective
        self.m.setObjective(quicksum(data.Q[i,j]*self.y[i,j] for i in range(self.I) for j in range(self.J)), GRB.MINIMIZE)
        #self.m.ModelSense =-1

        # Constraints
        self.c1 = self.m.addConstrs(quicksum(self.y[i,j] for i in range(self.I)) >= self.demand[j,s] for j in range(self.J))
        self.c2 = self.m.addConstrs(quicksum(self.y[i,j] for j in range(self.J)) <= X[i] for i in range(self.I))

    def solve(self):
        self.m.Params.OutputFlag=0
        self.m.optimize()

    def get_objective(self):
        if self.m.status == GRB.OPTIMAL or self.m.status == GRB.SUBOPTIMAL:
            return self.m.objVal
        else:
            print("OSP model status:", self.m.status)
            return None

    def get_dual(self):
        if self.m.status == GRB.OPTIMAL or self.m.status == GRB.SUBOPTIMAL:
            alpha = {j: self.c1[j].Pi for j in range(self.J)}
            beta = {i: self.c2[i].Pi for i in range(self.I)}
            return alpha, beta
        else:
            print("Dual values are unavailable. Model status:", self.m.status)
            return None, None

    def print_solution(self):
        print("Objective : ",self.m.objVal)
        print("y : ", self.m.getAttr('x',self.y))
        print("Pi1 : ", self.c1.Pi)
        print("Pi2 : ", self.c2.Pi)




class MWCut:
    """
    Magnanti-Wong cut generator for ONE scenario s.

    Works directly on the DUAL of the OSP:
        max  sum_j alpha_j d_js + sum_i beta_i x0_i
        s.t. alpha_j + beta_i <= Q_ij          (this is U, constraint (12)/(18))
             alpha >= 0, beta <= 0
    - X_bar, z_bar given  -> Magnanti-Wong problem (10)-(12): adds the
                             "stay optimal at X_bar" constraint (11).
    - X_bar, z_bar = None -> independent Magnanti-Wong problem (17)-(18).
    Returns (alpha, beta) in the same format as OSP.get_dual(), so it plugs
    straight into mp.add_oc(...).
    """
    def __init__(self, data, demand, s, x0, X_bar=None, z_bar=None, tol=1e-7):
        self.I, self.J = data.n_facilities, data.n_customers
        m = Model()
        m.Params.OutputFlag = 0
        self.alpha = m.addVars(self.J, lb=0, name="alpha")
        self.beta = m.addVars(self.I, lb=-GRB.INFINITY, ub=0, name="beta")
        m.addConstrs(self.alpha[j] + self.beta[i] <= data.Q[i, j]
                     for i in range(self.I) for j in range(self.J))
        if X_bar is not None:                       # constraint (11)
            # weak duality gives <= z_bar, so ">=" with a tiny slack == equality
            m.addConstr(quicksum(demand[j, s] * self.alpha[j] for j in range(self.J))
                        + quicksum(X_bar[i] * self.beta[i] for i in range(self.I))
                        >= z_bar - tol * (1 + abs(z_bar)))
        m.setObjective(quicksum(demand[j, s] * self.alpha[j] for j in range(self.J))
                       + quicksum(x0[i] * self.beta[i] for i in range(self.I)),
                       GRB.MAXIMIZE)
        self.m = m

    def solve(self):
        self.m.optimize()
        return self.m.status == GRB.OPTIMAL

    def get_dual(self):
        return ({j: self.alpha[j].X for j in range(self.J)},
                {i: self.beta[i].X for i in range(self.I)})
        
        

class CGLP:
    """
    Cut-generating LP (7)-(8) for the aggregated extended slave of YOUR problem.

    Slave of scenario s in the form  Q y >= r - T x,  y >= 0:
        demand rows   :  sum_i y_ijs        >= d_js     (T = 0)      multiplier alpha_sj >= 0
        capacity rows : -sum_j y_ijs        >= -x_i     (T = I)      multiplier gamma_si >= 0
        epigraph row  : -(1/S) sum_s sum_ij Q_ij y_ijs >= -eta       multiplier pi0      >= 0

    CGLP:  max  sum_s alpha_s.d_s - sum_s gamma_s.x* - pi0 * eta*
           s.t. alpha_sj - gamma_si - pi0*Q_ij/S <= 0    for every s, i, j   (pi^T Q <= pi0 d^T)
                w * sum gamma + w0 * pi0 = 1                                  (normalisation)
                alpha, gamma, pi0 >= 0
    Normalisation runs over the rows that contain x (the capacity rows, I(T)) and pi0.
    The model is built once; only the objective changes between calls.
    Cut for the master:  sum_s alpha_s.d_s - sum_s gamma_s.x - pi0 * eta <= 0
    (pi0 = 0 gives a feasibility cut, pi0 > 0 an optimality cut).
    """
    def __init__(self, data, demand, S,wa=0.0, wb=1.0, w0=1.0):
        self.I, self.J, self.S, self.demand = data.n_facilities, data.n_customers, S, demand
        I, J = self.I, self.J
        m = Model()
        m.Params.OutputFlag = 0
        self.alpha = m.addVars(S, J, lb=0, name="alpha")
        self.beta = m.addVars(S, I, lb=0, name="beta")
        self.pi0 = m.addVar(lb=0, name="pi0")
        m.addConstrs(self.alpha[s, j] - self.beta[s, i] - self.pi0 * (data.Q[i, j]) <= 0
                     for s in range(S) for i in range(I) for j in range(J))
        m.addConstr(wa * self.alpha.sum() + wb * self.beta.sum() + w0 * self.pi0 == 1, name="norm")
        self.m = m
        self.mf = None                       # feasibility LP, built only if needed (see solve)
        self._feas = False
    
    def solve(self, x, eta):
        I, J, S = self.I, self.J, self.S
        self.m.setObjective(
            quicksum(self.demand[j, s] * self.alpha[s, j] for s in range(S) for j in range(J))/S
            - quicksum(x[i] * self.beta[s, i] for s in range(S) for i in range(I))/S
            - eta * self.pi0, GRB.MAXIMIZE)
        self._feas = False
        self.m.optimize()
        if self.m.status == GRB.OPTIMAL:
            return self.m.objVal
        if self.m.status in (GRB.INF_OR_UNBD, GRB.UNBOUNDED):
            # Happens when the normalisation does not bound the multipliers (e.g. w = 0, i.e.
            # only pi0 = 1): the CGLP is then the plain dual of the slave, which is unbounded
            # exactly when x* cannot serve the demand. The unbounded direction is a feasibility
            # cut, so we get it from the pi0 = 0 problem with the normalisation sum(gamma) = 1.
            return self._solve_feasibility(x)
        raise RuntimeError(f"CGLP not optimal (status {self.m.status})")
    
    def _solve_feasibility(self, x):
        I, J, S = self.I, self.J, self.S
        if self.mf is None:
            mf = Model()
            mf.Params.OutputFlag = 0
            self.af = mf.addVars(S, J, lb=0, name="af")
            self.bf = mf.addVars(S, I, lb=0, name="bf")
            mf.addConstrs(self.af[s, j] - self.bf[s, i] <= 0
                          for s in range(S) for i in range(I) for j in range(J))
            mf.addConstr(self.bf.sum() == 1)          # bounded: alpha_sj <= min_i gamma_si
            self.mf = mf
        self.mf.setObjective(
            quicksum(self.demand[j, s] * self.af[s, j] for s in range(S) for j in range(J))/S
            - quicksum(x[i] * self.bf[s, i] for s in range(S) for i in range(I))/S, GRB.MAXIMIZE)
        self.mf.optimize()
        if self.mf.status != GRB.OPTIMAL:
            raise RuntimeError(f"CGLP feasibility problem not optimal (status {self.mf.status})")
        self._feas = True
        return self.mf.objVal
    
    def get_cut(self):
        """Returns (const, coef, pi0) with the cut  const + coef . x - pi0 * eta <= 0."""
        I, J, S = self.I, self.J, self.S
        if self._feas:                                  # feasibility cut from the fallback LP
            const = sum(self.demand[j, s] * self.af[s, j].X for s in range(S) for j in range(J))/S
            coef = np.array([-sum(self.bf[s, i].X for s in range(S)) for i in range(I)])/S
            return const, coef, 0.0
        const = sum(self.demand[j, s] * self.alpha[s, j].X for s in range(S) for j in range(J))/S
        coef = np.array([-sum(self.beta[s, i].X for s in range(S)) for i in range(I)])/S
        return const, coef, self.pi0.X
    
    
    
    
class FSPAll:
    """Feasibility subproblem of all scenarios at once."""
    def __init__(self, data, demand, S, X):
        I, J = data.n_facilities, data.n_customers
        self.I, self.J, self.S = I, J, S
        m = Model(); m.Params.OutputFlag = 0
        self.wm = m.addVars(I, S, lb=0); self.wp = m.addVars(J, S, lb=0); self.y = m.addVars(I, J, S, lb=0)
        m.setObjective(quicksum(self.wm.values()) + quicksum(self.wp.values()), GRB.MINIMIZE)
        self.c1 = m.addConstrs((quicksum(self.y[i, j, s] for i in range(I)) + self.wp[j, s] >= demand[j, s]
                                for j in range(J) for s in range(S)))
        self.c2 = m.addConstrs((quicksum(self.y[i, j, s] for j in range(J)) - self.wm[i, s] <= X[i]
                                for i in range(I) for s in range(S)))
        self.m = m
    def solve(self): self.m.optimize()
    def violations(self):      # total slack per scenario (> 0: that scenario is infeasible at X)
        return [sum(self.wm[i, s].X for i in range(self.I)) + sum(self.wp[j, s].X for j in range(self.J))
                for s in range(self.S)]
    def get_duals(self):       # (sigma_list indexed by facility, pi_list indexed by customer)
        return ([{i: self.c2[i, s].Pi for i in range(self.I)} for s in range(self.S)],
                [{j: self.c1[j, s].Pi for j in range(self.J)} for s in range(self.S)])


class OSPAll:
    """Optimality subproblem of all scenarios at once."""
    def __init__(self, data, demand, S, X):
        I, J = data.n_facilities, data.n_customers
        self.I, self.J, self.S, self.data = I, J, S, data
        m = Model(); m.Params.OutputFlag = 0
        self.y = m.addVars(I, J, S, lb=0)
        m.setObjective(quicksum(data.Q[i, j] * self.y[i, j, s] for i in range(I) for j in range(J) for s in range(S)),
                       GRB.MINIMIZE)
        self.c1 = m.addConstrs((quicksum(self.y[i, j, s] for i in range(I)) >= demand[j, s]
                                for j in range(J) for s in range(S)))
        self.c2 = m.addConstrs((quicksum(self.y[i, j, s] for j in range(J)) <= X[i]
                                for i in range(I) for s in range(S)))
        self.m = m
    def solve(self): self.m.optimize()
    def objectives(self):      # Q^P(X, s) for each scenario
        d = self.data
        return [sum(d.Q[i, j] * self.y[i, j, s].X for i in range(self.I) for j in range(self.J))
                for s in range(self.S)]
    def get_duals(self):       # (alpha_list indexed by customer, beta_list indexed by facility)
        return ([{j: self.c1[j, s].Pi for j in range(self.J)} for s in range(self.S)],
                [{i: self.c2[i, s].Pi for i in range(self.I)} for s in range(self.S)])


class MWCutAll:
    """(Independent) Magnanti-Wong problem for all scenarios at once.
    With X_bar and z_list: one tightness constraint per scenario. Without: independent MW."""
    def __init__(self, data, demand, S, x0, X_bar=None, z_list=None, tol=1e-7):
        I, J = data.n_facilities, data.n_customers
        self.I, self.J, self.S = I, J, S
        m = Model(); m.Params.OutputFlag = 0
        self.alpha = m.addVars(S, J, lb=0)
        self.beta = m.addVars(S, I, lb=-GRB.INFINITY, ub=0)
        m.addConstrs((self.alpha[s, j] + self.beta[s, i] <= data.Q[i, j]
                      for s in range(S) for i in range(I) for j in range(J)))
        if X_bar is not None:
            for s in range(S):
                m.addConstr(quicksum(demand[j, s] * self.alpha[s, j] for j in range(J))
                            + quicksum(X_bar[i] * self.beta[s, i] for i in range(I))
                            >= z_list[s] - tol * (1 + abs(z_list[s])))
        m.setObjective(quicksum(demand[j, s] * self.alpha[s, j] for s in range(S) for j in range(J))
                       + quicksum(x0[i] * self.beta[s, i] for s in range(S) for i in range(I)), GRB.MAXIMIZE)
        self.m = m
    def solve(self):
        self.m.optimize(); return self.m.status == GRB.OPTIMAL
    def get_duals(self):
        return ([{j: self.alpha[s, j].X for j in range(self.J)} for s in range(self.S)],
                [{i: self.beta[s, i].X for i in range(self.I)} for s in range(self.S)])
        
        
        
class MultiCutMasterProblem:
    """
    Multi-cut master:  min  sum_i C_i x_i + (1/S) sum_s eta_s
                       0 <= x_i <= M_i,   eta_s >= 0
    One variable eta_s per scenario, so every scenario gets its OWN optimality cut
        eta_s >= sum_j alpha_sj D_js + sum_i beta_si x_i
    instead of one cut for the average. Feasibility cuts are per scenario as well.
    """
    def __init__(self, data, demand, S):
        self.data, self.demand, self.S = data, demand, S
        self.I, self.J = data.n_facilities, data.n_customers
        m = Model(); m.Params.OutputFlag = 0
        self.x = m.addVars(self.I, lb=0, ub=[data.M[i] for i in range(self.I)], name="x")
        self.eta = m.addVars(S, lb=0, name="eta")
        m.setObjective(quicksum(data.C[i] * self.x[i] for i in range(self.I))
                       + quicksum(self.eta[s] for s in range(S)) / S, GRB.MINIMIZE)
        self.m = m
 
    def solve(self):
        self.m.optimize()
        if self.m.status != GRB.OPTIMAL:
            raise RuntimeError(f"multi-cut master not optimal (status {self.m.status})")
 
    def get_X(self):
        return {i: self.x[i].X for i in range(self.I)}
 
    def get_etas(self):
        return [self.eta[s].X for s in range(self.S)]
 
    def get_objective(self):
        return self.m.objVal
 
    def add_oc_scenario(self, s, alpha_s, beta_s):
        """eta_s >= sum_j alpha_s[j] D_js + sum_i beta_s[i] x_i"""
        self.m.addConstr(self.eta[s] >= sum(alpha_s[j] * self.demand[j, s] for j in range(self.J))
                         + quicksum(beta_s[i] * self.x[i] for i in range(self.I)))
 
    def add_fc_scenario(self, s, sigma_s, pi_s):
        """sum_i sigma_s[i] x_i + sum_j pi_s[j] D_js <= 0   (sigma: facility duals, pi: customer duals)"""
        self.m.addConstr(quicksum(sigma_s[i] * self.x[i] for i in range(self.I))
                         + sum(pi_s[j] * self.demand[j, s] for j in range(self.J)) <= 0)






class CGLPMW(CGLP):
    """CGLP with a second, Magnanti-Wong, stage that chooses among the optimal cuts of stage 1."""
    def solve(self, x, eta):
        self._stored = None
        return super().solve(x, eta)

    def refine(self, x, eta, v, x0, eta0, tol=1e-7):
        """Stage 2. Returns True if the cut was changed. Does nothing for a feasibility cut."""
        if self._feas:
            return False
        I, J, S = self.I, self.J, self.S
        d = self.demand
        dem = quicksum(d[j, s] * self.alpha[s, j] for s in range(S) for j in range(J))
        con = self.m.addConstr(
            dem - quicksum(x[i] * self.gamma[s, i] for s in range(S) for i in range(I)) - eta * self.pi0
            >= v - tol * (1 + abs(v)))                                   # stay as violated at (x*, eta*)
        self.m.setObjective(
            dem - quicksum(x0[i] * self.gamma[s, i] for s in range(S) for i in range(I)) - eta0 * self.pi0,
            GRB.MAXIMIZE)
        self.m.optimize()
        ok = self.m.status == GRB.OPTIMAL
        if ok:
            self._stored = super().get_cut()                             # read before the model changes
        self.m.remove(con)
        if not ok:                                                       # numerical trouble: keep stage 1
            super().solve(x, eta)
        return ok

    def get_cut(self):
        return self._stored if getattr(self, "_stored", None) is not None else super().get_cut()

